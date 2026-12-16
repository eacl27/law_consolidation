#!/usr/bin/env python3
"""Helpers of unit_timing.py: dates, build stamps, the crawl log, files, corrections.

Conventions
- A build stamp is the 14-digit attribute <dokumente builddate="YYYYMMDDhhmmss"> of a
  statute file. Its date part is read as a calendar day in Germany (Europe/Berlin).
- A check is one entry of the archive's crawl log. Entries before LOG_ZONE_SWITCH are
  read as Europe/Berlin local time, entries from that instant on as UTC.
- Unit key: (law, document_id, unit_id). Amending act: document_id (Gazette
  year/issue/document number).
"""

from __future__ import annotations

import datetime as dt
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.common import files, keys  # noqa: E402 (needs the path entry above)

BERLIN = ZoneInfo("Europe/Berlin")
UTC = dt.timezone.utc  # noqa: UP017 (runs under /usr/bin/python3 3.10)
# Naive: crawl-log entries before this instant are Berlin local time, later ones UTC.
LOG_ZONE_SWITCH = dt.datetime(2020, 5, 1)
LAWS = list(keys.LAWS)  # a list, so that a script can append "all"
ONE_DAY = dt.timedelta(days=1)
LOG_LINE = re.compile(r"- (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)\s*")
STAMP_RE = re.compile(r'<dokumente\s[^>]*builddate="(\d{14})"')

HERE = Path(__file__).resolve().parent
CLONE = HERE.parent.parent
DEFAULT_INPUTS = HERE / "inputs"
# The 37 corrected effective dates (date variant corrected37), in DEFAULT_INPUTS.
CORRECTIONS_FILE = "date_corrections.json"

UnitKey = tuple[str, str, str]

# The unit key (law, document_id, unit_id) and the SHA-256 digest of a file.
unit_key = keys.cohort_key
sha256_file = files.sha256_file


# ---------------------------------------------------------------- dates and stamps
def parse_date(text: str) -> dt.date:
    """The date of an ISO string "YYYY-MM-DD"."""
    return dt.date.fromisoformat(text)


def stamp_date(stamp: str) -> dt.date:
    """Calendar day of a build stamp "YYYYMMDDhhmmss"."""
    return dt.date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:8]))


def stamp_naive(stamp: str) -> dt.datetime:
    """Naive datetime of a build stamp "YYYYMMDDhhmmss"."""
    return dt.datetime(
        int(stamp[:4]),
        int(stamp[4:6]),
        int(stamp[6:8]),
        int(stamp[8:10]),
        int(stamp[10:12]),
        int(stamp[12:14]),
    )


def stamp_iso(stamp: str) -> str:
    """ISO form "YYYY-MM-DDThh:mm:ss" of a build stamp."""
    return stamp_naive(stamp).isoformat(timespec="seconds")


def parse_utc(text: str) -> dt.datetime:
    """Aware datetime of a UTC time written "YYYY-MM-DDThh:mm:ssZ"."""
    return dt.datetime.fromisoformat(text.replace("Z", "+00:00"))


def format_utc(t: dt.datetime) -> str:
    """ISO form of an aware UTC datetime, with "Z" as the offset."""
    return t.isoformat().replace("+00:00", "Z")


def berlin_date(t: dt.datetime) -> dt.date:
    """Calendar day in Europe/Berlin of an aware datetime."""
    return t.astimezone(BERLIN).date()


def read_snapshot_stamp(path: Path) -> str:
    """Build stamp of a statute file, taken from the root element (first 4,000
    characters)."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        head = fh.read(4000)
    m = STAMP_RE.search(head)
    if m is None:
        raise ValueError(f"no build stamp in {path}")
    return m.group(1)


def read_checks(log_path: Path) -> list[dt.datetime]:
    """Checks of the crawl log as aware UTC datetimes, in file order (which must be
    ascending)."""
    checks = []
    lines = Path(log_path).read_text(encoding="utf-8").splitlines()
    for no, line in enumerate(lines, 1):
        m = LOG_LINE.fullmatch(line)
        if m is None:
            if line.strip() in ("", "# Checked source at:"):
                continue
            raise ValueError(f"unexpected line {no} in {log_path}: {line!r}")
        naive = dt.datetime.fromisoformat(m.group(1))
        zone = BERLIN if naive < LOG_ZONE_SWITCH else UTC
        checks.append(naive.replace(tzinfo=zone).astimezone(UTC))
    if checks != sorted(checks) or len(set(checks)) != len(checks):
        raise ValueError("crawl log is not strictly ascending")
    return checks


# ---------------------------------------------------------------- files
def read_csv(path: Path) -> list[dict]:
    """All rows of a CSV file with a header line."""
    return files.read_csv(path)


def read_json(path: Path) -> Any:
    """The parsed content of a JSON file."""
    return files.read_json(path)


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    """Write rows under a header line, with LF line ends; a missing key or None gives an
    empty cell, keys outside fieldnames are left out. Creates the parent folder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    files.write_csv(
        path, rows, fieldnames, lineterminator=files.CSV_LF, none_as_empty=True
    )


def write_json(path: Path, obj: Any) -> None:
    """Write JSON with indent 1, sorted keys, non-ASCII characters as they are and a
    final newline. Creates the parent folder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    files.write_json(
        path, obj, indent=1, sort_keys=True, ensure_ascii=False, final_newline=True
    )


# ---------------------------------------------------------------- units and builds
def load_units(lag_path: Path) -> list[dict]:
    """The cohort units of lag.json (key "cases"); their unit keys must be unique."""
    units = files.read_json(lag_path)["cases"]
    if len({unit_key(u) for u in units}) != len(units):
        raise ValueError("unit keys in lag.json are not unique")
    return units


def load_corrections(path: Path, units: list[dict]) -> dict[UnitKey, str]:
    """Map unit key -> corrected effective date.

    File format: {"corrections": [{"law", "document_id", "unit_ids": "ALL" | [unit_id,
    ...], "gold_date"}, ...]}. Every entry must match at least one unit and every listed
    unit_id must exist; a unit matched twice with different dates is an error.
    """
    fix: dict[UnitKey, str] = {}
    by_doc: dict[tuple[str, str], list[dict]] = {}
    for u in units:
        by_doc.setdefault((u["law"], u["document_id"]), []).append(u)
    for c in files.read_json(path)["corrections"]:
        law, doc = c["law"], c["document_id"]
        cands = by_doc.get((law, doc), [])
        if c["unit_ids"] == "ALL":
            hit = cands
        else:
            have = {u["unit_id"] for u in cands}
            missing = [x for x in c["unit_ids"] if x not in have]
            if missing:
                raise ValueError(
                    f"correction names unknown units {law} {doc} {missing}"
                )
            hit = [u for u in cands if u["unit_id"] in set(c["unit_ids"])]
        if not hit:
            raise ValueError(f"correction matches no unit: {law} {doc}")
        parse_date(c["gold_date"])
        for u in hit:
            k = unit_key(u)
            if k in fix and fix[k] != c["gold_date"]:
                raise ValueError(f"two corrections for {k}")
            fix[k] = c["gold_date"]
    return fix


def parse_named_paths(items: list[str] | None) -> list[tuple[str, Path]]:
    """Parse repeated NAME=PATH arguments."""
    out = []
    for it in items or []:
        name, sep, p = it.partition("=")
        if not sep or not name or not re.fullmatch(r"[a-z0-9_]+", name):
            raise SystemExit(f"expected NAME=PATH with NAME in [a-z0-9_]+, got {it!r}")
        out.append((name, Path(p)))
    return out


def builds_by_law(builds: list[dict]) -> dict[str, list[dict]]:
    """Rows of archive_builds.csv per statute, ordered by build stamp."""
    return {
        law: sorted(
            (b for b in builds if b["law"] == law), key=lambda b: b["build_stamp"]
        )
        for law in LAWS
    }
