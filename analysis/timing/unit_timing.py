#!/usr/bin/env python3
r"""Timing table per unit and window: first full day online against the effective date.

When did the portal's XML first contain an amendment unit, relative to its effective
date? Runs from this repository alone. The paper reads the columns first_build_stamp,
last_check_before_retrieval_utc and effective_date_corrected37 and classifies the units
by the end of the effective day (analysis/paper/timing_numbers.py). The status columns
written here use the stricter cut-off "online from the start of the effective day".

Command line, from the root of the repository:
    python3 analysis/timing/unit_timing.py --out-dir runs/timing
    (--corrections NAME=PATH may be repeated; each adds one date variant next to
    "released"; without it, corrected37 is read from --inputs-dir. Adjudicated dates are
    passed the same way, e.g. --corrections adjudicated=<path>.)

Inputs:
    <clone>/data/lag.json                    per unit: law, document_id, unit_id,
                                             published_at, gold_date, window,
                                             from_date, to_date
    <clone>/data/snapshots/<law>/<date>.xml  only the root attribute builddate is read
    <inputs-dir>/archive_builds.csv          the 507 archived builds (see README.md)
    <inputs-dir>/quantlaw/log.md             pinned crawl log of the archive
    NAME=PATH corrections files              {"corrections": [{law, document_id,
                                             unit_ids, gold_date}]}

Outputs (in --out-dir):
    unit_timing.csv        one row per unit (1,862)
    window_timing.csv      one row per window (149)
    unit_timing_meta.json  input hashes, and per variant the units by status and
                           measurement class

Definitions
    E      effective date of the unit; the amendment is in force from 00:00
           Europe/Berlin on E. Variant "released": gold_date of lag.json. Variant
           NAME: gold_date replaced where NAME's file says so.
    P      promulgation date (published_at). Lead time = E - P in days.
    b+     build stamp of the unit's later snapshot
           <clone>/data/snapshots/<law>/<to_date>.xml: the first archived build that
           contains the change.
    b-     the archived build of the same statute with the largest build stamp below
           b+.
    c+     the check that retrieved b+: the crawl-log entry equal to the commit time
           of that archived version.
    c-     the crawl-log entry immediately before c+ (the last check that did not
           retrieve b+).
    date() calendar day in Europe/Berlin; a build stamp is read as Berlin local time.
    O_hi   = date(b+) + 1 day (first full day online if no earlier build held the
           change)
    O_lo   = min(date(c-), date(b+)) + 1 day (a check on date(c-) still saw the file
           without the change)
    measurement class: "exact" if O_lo = O_hi, else "interval".
    status: "retroactive" if E < P; else "on time" if O_hi <= E;
            "verified late" if O_lo > E; otherwise "undetermined".
    delay bounds in days: O_lo - E and O_hi - E.
    left-truncated: max(E, P + 1 day) <= date(build stamp of the statute's first
           snapshot in the clone) + 1 day; such a unit could enter the cohort only if
           it was late (a build made in time would not differ from the first
           snapshot). Flagged, not removed.
    online_lo_given_promulgation = max(O_lo, P + 1 day): the lower bound under the
           added assumption that no build holds a change before the evening of its
           promulgation day. It never changes a status (every comparable unit has
           E >= P + 1 day); it is used for processing times only.
           exact_given_promulgation = 1 if this bound equals O_hi.
Standard library and analysis.common (through tlib) only; deterministic.

"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tlib  # noqa: E402 (needs the sys.path entry above)

STATUSES = ("on time", "verified late", "undetermined", "retroactive")
# Columns of unit_timing.csv: the unit, one group per date variant (NAME appended), the
# columns copied from the unit's window, and the bounds given the promulgation date.
UNIT_COLUMNS = (
    "law",
    "amending_act_id",
    "unit_id",
    "window",
    "from_date",
    "to_date",
    "promulgation_date",
)
VARIANT_COLUMNS = (
    "effective_date",
    "lead_days",
    "status",
    "delay_lo_days",
    "delay_hi_days",
    "left_truncated",
)
WINDOW_COLUMNS_OF_UNIT = (
    "first_build_stamp",
    "first_build_date",
    "prev_build_stamp",
    "prev_build_date",
    "retrieval_check_utc",
    "last_check_before_retrieval_utc",
    "last_check_before_retrieval_berlin_date",
    "days_between_last_check_and_retrieval",
    "online_lo",
    "online_hi",
    "interval_width_days",
    "measurement_class",
    "intermediate_archived_builds",
    "retrieved_by_first_check_after_stamp",
)
PROMULGATION_COLUMNS = (
    "online_lo_given_promulgation",
    "exact_given_promulgation",
    "build_before_promulgation_day",
)
WINDOW_FIELDS = [
    "law",
    "window",
    "from_date",
    "to_date",
    "units",
    "from_build_stamp",
    "first_build_stamp",
    "first_build_date",
    "first_build_archive_file",
    "retrieval_check_utc",
    "retrieval_check_berlin_date",
    "prev_build_stamp",
    "prev_build_date",
    "prev_build_archive_file",
    "last_check_before_retrieval_utc",
    "last_check_before_retrieval_berlin_date",
    "days_between_last_check_and_retrieval",
    "checks_without_change_since_prev_build",
    "online_lo",
    "online_hi",
    "interval_width_days",
    "measurement_class",
    "last_check_after_build_date",
    "retrieved_by_first_check_after_stamp",
    "intermediate_archived_builds",
]


def classify(e: dt.date, p: dt.date, o_lo: dt.date, o_hi: dt.date) -> str:
    """Status of a unit with effective date e, promulgation date p and first full day
    online in [o_lo, o_hi]."""
    if e < p:
        return "retroactive"
    if o_hi <= e:
        return "on time"
    if o_lo > e:
        return "verified late"
    return "undetermined"


def snapshot_stamps(clone: Path) -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    """Build stamp of every snapshot of the clone by (law, date), and the smallest
    stamp per statute."""
    snap_stamp: dict[tuple[str, str], str] = {}
    first_snapshot_stamp: dict[str, str] = {}
    for law in tlib.LAWS:
        snapshot_files = sorted((clone / "data" / "snapshots" / law).glob("*.xml"))
        for f in snapshot_files:
            snap_stamp[(law, f.stem)] = tlib.read_snapshot_stamp(f)
        first_snapshot_stamp[law] = min(
            snap_stamp[(law, f.stem)] for f in snapshot_files
        )
    return snap_stamp, first_snapshot_stamp


def window_timing(
    units: list[dict],
    snap_stamp: dict[tuple[str, str], str],
    builds: list[dict],
    checks: list[dt.datetime],
) -> dict[tuple[str, str, str], dict]:
    """Per window (law, from_date, to_date) of the cohort: the first archived build with
    the change (b+), the build before it (b-), the retrieving check (c+), the check
    before it (c-) and the bounds O_lo and O_hi of the first full day online."""
    check_pos = {c: i for i, c in enumerate(checks)}
    by_law = tlib.builds_by_law(builds)
    pos_in_law = {
        (b["law"], b["build_stamp"]): i
        for law in by_law
        for i, b in enumerate(by_law[law])
    }
    windows: dict[tuple[str, str, str], dict] = {}
    for law, f, t in sorted({(u["law"], u["from_date"], u["to_date"]) for u in units}):
        name = f"{law} {f}__{t}"
        b_plus = snap_stamp[(law, t)]
        b_from = snap_stamp[(law, f)]
        if (law, b_plus) not in pos_in_law or (law, b_from) not in pos_in_law:
            raise SystemExit(f"snapshot of window {name} is not an archived build")
        i = pos_in_law[(law, b_plus)]
        j = pos_in_law[(law, b_from)]
        if not j < i:
            raise SystemExit(f"window {name}: snapshots are not in build order")
        arch = by_law[law][i]
        prev = by_law[law][i - 1]
        c_plus = tlib.parse_utc(arch["commit_time_utc"])
        if c_plus not in check_pos:
            raise SystemExit(
                f"commit time {arch['commit_time_utc']} is not in the crawl log"
            )
        k = check_pos[c_plus]
        if k == 0:
            raise SystemExit(
                "the retrieving check is the first log entry; no earlier check exists"
            )
        c_minus = checks[k - 1]
        c_prev_build = tlib.parse_utc(prev["commit_time_utc"])
        stamp_instant = tlib.stamp_naive(b_plus).replace(tzinfo=tlib.BERLIN)
        first_after = next((c for c in checks if c > stamp_instant), None)
        d_b = tlib.stamp_date(b_plus)
        d_c = tlib.berlin_date(c_minus)
        o_hi = d_b + tlib.ONE_DAY
        o_lo = min(d_c, d_b) + tlib.ONE_DAY
        windows[(law, f, t)] = {
            "law": law,
            "window": f"{f}__{t}",
            "from_date": f,
            "to_date": t,
            "first_build_stamp": tlib.stamp_iso(b_plus),
            "first_build_date": d_b.isoformat(),
            "first_build_archive_file": arch["archive_file"],
            "retrieval_check_utc": tlib.format_utc(c_plus),
            "retrieval_check_berlin_date": tlib.berlin_date(c_plus).isoformat(),
            "prev_build_stamp": tlib.stamp_iso(prev["build_stamp"]),
            "prev_build_date": tlib.stamp_date(prev["build_stamp"]).isoformat(),
            "prev_build_archive_file": prev["archive_file"],
            "last_check_before_retrieval_utc": tlib.format_utc(c_minus),
            "last_check_before_retrieval_berlin_date": d_c.isoformat(),
            "days_between_last_check_and_retrieval": (
                tlib.berlin_date(c_plus) - d_c
            ).days,
            "checks_without_change_since_prev_build": k - 1 - check_pos[c_prev_build],
            "online_lo": o_lo.isoformat(),
            "online_hi": o_hi.isoformat(),
            "interval_width_days": (o_hi - o_lo).days,
            "measurement_class": "exact" if o_lo == o_hi else "interval",
            "last_check_after_build_date": int(d_c > d_b),
            "retrieved_by_first_check_after_stamp": int(first_after == c_plus),
            "intermediate_archived_builds": i - j - 1,
            "from_build_stamp": tlib.stamp_iso(b_from),
        }
    return windows


def unit_rows(
    units: list[dict],
    windows: dict[tuple[str, str, str], dict],
    variants: list[tuple[str, dict]],
    first_snapshot_stamp: dict[str, str],
) -> tuple[list[dict], dict[str, Counter]]:
    """One row per unit, in unit-key order, and per variant the units counted by
    (status, measurement class)."""
    rows = []
    counts: dict[str, Counter] = {name: Counter() for name, _ in variants}
    for u in sorted(units, key=tlib.unit_key):
        w = windows[(u["law"], u["from_date"], u["to_date"])]
        p = tlib.parse_date(u["published_at"])
        o_lo = tlib.parse_date(w["online_lo"])
        o_hi = tlib.parse_date(w["online_hi"])
        row = {
            "law": u["law"],
            "amending_act_id": u["document_id"],
            "unit_id": u["unit_id"],
            "window": w["window"],
            "from_date": u["from_date"],
            "to_date": u["to_date"],
            "promulgation_date": u["published_at"],
        }
        trunc_limit = tlib.stamp_date(first_snapshot_stamp[u["law"]]) + tlib.ONE_DAY
        lo_p = max(o_lo, p + tlib.ONE_DAY)
        row["online_lo_given_promulgation"] = lo_p.isoformat()
        row["exact_given_promulgation"] = int(lo_p == o_hi)
        row["build_before_promulgation_day"] = int(o_hi <= p)
        for name, fix in variants:
            e = tlib.parse_date(fix.get(tlib.unit_key(u), u["gold_date"]))
            status = classify(e, p, o_lo, o_hi)
            row[f"effective_date_{name}"] = e.isoformat()
            row[f"lead_days_{name}"] = (e - p).days
            row[f"status_{name}"] = status
            row[f"delay_lo_days_{name}"] = (o_lo - e).days
            row[f"delay_hi_days_{name}"] = (o_hi - e).days
            row[f"left_truncated_{name}"] = int(max(e, p + tlib.ONE_DAY) <= trunc_limit)
            counts[name][(status, w["measurement_class"])] += 1
        for k in WINDOW_COLUMNS_OF_UNIT:
            row[k] = w[k]
        rows.append(row)
    return rows, counts


def unit_fields(variant_names: list[str]) -> list[str]:
    """Columns of unit_timing.csv."""
    per_variant = [f"{c}_{name}" for name in variant_names for c in VARIANT_COLUMNS]
    return [*UNIT_COLUMNS, *per_variant, *WINDOW_COLUMNS_OF_UNIT, *PROMULGATION_COLUMNS]


def window_rows(
    windows: dict[tuple[str, str, str], dict], units: list[dict]
) -> list[dict]:
    """One row per window, in key order, with its number of units."""
    per_window = Counter((u["law"], u["from_date"], u["to_date"]) for u in units)
    return [{**windows[key], "units": per_window[key]} for key in sorted(windows)]


def status_summary(name: str, rows: list[dict], counts: Counter) -> dict:
    """Counts of one date variant for unit_timing_meta.json (and the printout)."""
    comparable = [r for r in rows if r[f"status_{name}"] != "retroactive"]
    return {
        "by_status": {
            s: sum(v for (st, _), v in counts.items() if st == s) for s in STATUSES
        },
        "by_status_and_class": {
            f"{s} / {c}": v for (s, c), v in sorted(counts.items())
        },
        "comparable": sum(v for (st, _), v in counts.items() if st != "retroactive"),
        "left_truncated_comparable": sum(
            1 for r in comparable if r[f"left_truncated_{name}"]
        ),
        "comparable_exact_given_promulgation": sum(
            1 for r in comparable if r["exact_given_promulgation"]
        ),
        "min_lead_days_comparable": min(r[f"lead_days_{name}"] for r in comparable),
    }


def build_meta(
    input_files: list[Path],
    variants: list[tuple[str, dict]],
    rows: list[dict],
    wrows: list[dict],
    first_snapshot_stamp: dict[str, str],
    counts: dict[str, Counter],
) -> dict:
    """Content of unit_timing_meta.json."""
    days_to_upper_bound = [
        (tlib.parse_date(r["online_hi"]) - tlib.parse_date(r["promulgation_date"])).days
        for r in rows
    ]
    return {
        "script": str(Path(__file__).resolve()),
        "inputs": {str(path): tlib.sha256_file(path) for path in input_files},
        "variants": {
            name: {"units_with_changed_date": len(fix)} for name, fix in variants
        },
        "units": len(rows),
        "windows": len(wrows),
        "windows_by_class": dict(Counter(w["measurement_class"] for w in wrows)),
        "units_by_class": dict(Counter(r["measurement_class"] for r in rows)),
        "units_exact_given_promulgation": sum(
            r["exact_given_promulgation"] for r in rows
        ),
        "units_with_build_before_promulgation_day": sum(
            r["build_before_promulgation_day"] for r in rows
        ),
        "min_days_from_promulgation_to_upper_bound": min(days_to_upper_bound),
        "windows_last_check_after_build_date": sum(
            w["last_check_after_build_date"] for w in wrows
        ),
        "windows_not_retrieved_by_first_check_after_stamp": sum(
            1 for w in wrows if not w["retrieved_by_first_check_after_stamp"]
        ),
        "first_snapshot_stamp_per_statute": {
            law: tlib.stamp_iso(s) for law, s in first_snapshot_stamp.items()
        },
        "status_by_variant": {
            name: status_summary(name, rows, counts[name]) for name, _ in variants
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clone", default=str(tlib.CLONE))
    ap.add_argument("--inputs-dir", default=str(tlib.DEFAULT_INPUTS))
    ap.add_argument("--corrections", action="append", default=None, metavar="NAME=PATH")
    ap.add_argument("--out-dir", default="runs/timing")
    args = ap.parse_args()
    clone = Path(args.clone)
    inputs = Path(args.inputs_dir)
    out = Path(args.out_dir)
    corrections = args.corrections
    if corrections is None:
        corrections = [f"corrected37={inputs / tlib.CORRECTIONS_FILE}"]
    named = tlib.parse_named_paths(corrections)
    if any(n == "released" for n, _ in named):
        raise SystemExit("the variant name 'released' is reserved")

    lag_path = clone / "data" / "lag.json"
    log_path = inputs / "quantlaw" / "log.md"
    builds_path = inputs / "archive_builds.csv"
    units = tlib.load_units(lag_path)
    checks = tlib.read_checks(log_path)
    builds = tlib.read_csv(builds_path)
    variants: list[tuple[str, dict]] = [("released", {})]
    for name, path in named:
        variants.append((name, tlib.load_corrections(path, units)))
    snap_stamp, first_snapshot_stamp = snapshot_stamps(clone)
    windows = window_timing(units, snap_stamp, builds, checks)

    rows, counts = unit_rows(units, windows, variants, first_snapshot_stamp)
    fields = unit_fields([name for name, _ in variants])
    tlib.write_csv(out / "unit_timing.csv", fields, rows)
    wrows = window_rows(windows, units)
    tlib.write_csv(out / "window_timing.csv", WINDOW_FIELDS, wrows)
    input_files = [lag_path, builds_path, log_path, *(path for _, path in named)]
    meta = build_meta(input_files, variants, rows, wrows, first_snapshot_stamp, counts)
    tlib.write_json(out / "unit_timing_meta.json", meta)

    for name, _ in variants:
        print(name, meta["status_by_variant"][name])
    print(
        "windows by class",
        meta["windows_by_class"],
        "| units by class",
        meta["units_by_class"],
    )
    print(
        f"wrote {out / 'unit_timing.csv'} ({len(rows)} rows), "
        f"{out / 'window_timing.csv'} ({len(wrows)} rows)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
