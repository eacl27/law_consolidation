"""Numbers of Sections 4 and 5.1, Figures 4 and 5, Table 2, and Appendix A.

The input is the per-unit timing table that ``analysis/timing/unit_timing.py`` derives
from the archive's log of checks, the build stamps of the archived files and the
reviewed effective dates including the 18 verified Gazette commencement corrections
(``results/timing/unit_timing.csv``).

A unit is *late* if the archive still found the old text on a day after the effective
date, *on time* if the file with the change was built on or before the effective date,
and *undetermined* otherwise. Units that took effect before their act was published are
left out. Days are calendar days in Germany.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from statistics import median
from zoneinfo import ZoneInfo

from analysis.common import files
from analysis.paper import runs as r

BERLIN = ZoneInfo("Europe/Berlin")
EFFECTIVE = "effective_date_corrected37"
LAWS = ("bgb", "stgb", "estg", "hgb")


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def classify(row: dict[str, str]) -> str | None:
    """``on time``, ``late`` or ``undetermined``; None for a retroactive unit."""
    effective = date.fromisoformat(row[EFFECTIVE])
    if effective < date.fromisoformat(row["promulgation_date"]):
        return None
    built = datetime.fromisoformat(row["first_build_stamp"]).date()
    if built <= effective:
        return "on time"
    old_text = _utc(row["last_check_before_retrieval_utc"]).astimezone(BERLIN).date()
    return "late" if old_text > effective else "undetermined"


def _saved_date(row: dict[str, str]) -> date:
    return _utc(row["retrieval_check_utc"]).astimezone(BERLIN).date()


def numbers() -> dict[str, dict[str, str]]:
    rows = files.read_csv(r.RESULTS / "timing" / "unit_timing.csv")
    status = [(row, classify(row)) for row in rows]
    counted = [(row, kind) for row, kind in status if kind]
    out: dict[str, str] = {
        "units": str(len(rows)),
        "units that took effect before publication": str(len(rows) - len(counted)),
        "units compared": str(len(counted)),
    }
    for law in (*LAWS, "all"):
        mine = [kind for row, kind in counted if law in ("all", row["law"])]
        for kind in ("on time", "late", "undetermined"):
            number = mine.count(kind)
            out[f"{law}: {kind}"] = f"{number} ({100 * number / len(mine):.1f}%)"
    late = sum(kind == "late" for _, kind in counted)
    unknown = sum(kind == "undetermined" for _, kind in counted)
    out["share if all undetermined units were late"] = (
        f"{100 * (late + unknown) / len(counted):.1f}%"
    )
    other = [kind for row, kind in counted if row["law"] != "estg"]
    out["late share outside the Income Tax Act"] = (
        f"{100 * other.count('late') / len(other):.1f}%"
    )
    out.update(_delays([row for row, kind in counted if kind == "late"]))
    out.update(_dense(counted))
    out["on time, file built on the day before the effective day"] = str(
        sum(
            kind == "on time"
            and date.fromisoformat(row[EFFECTIVE])
            - datetime.fromisoformat(row["first_build_stamp"]).date()
            == timedelta(days=1)
            for row, kind in counted
        )
    )
    out["on time, file built on the effective day"] = str(
        sum(
            kind == "on time" and row["first_build_date"] == row[EFFECTIVE]
            for row, kind in counted
        )
    )
    saved_after_ontime = [
        row
        for row, kind in counted
        if kind == "on time" and _saved_date(row) > date.fromisoformat(row[EFFECTIVE])
    ]
    out["on time, snapshot first saved after the effective date"] = str(
        len(saved_after_ontime)
    )
    out["on time, saved after effective date, built on effective date"] = str(
        sum(row["first_build_date"] == row[EFFECTIVE] for row in saved_after_ontime)
    )
    out["on time, saved after effective date, built day before"] = str(
        sum(
            date.fromisoformat(row[EFFECTIVE])
            - datetime.fromisoformat(row["first_build_stamp"]).date()
            == timedelta(days=1)
            for row in saved_after_ontime
        )
    )
    saved_late_upper = sum(
        _saved_date(row) > date.fromisoformat(row[EFFECTIVE]) for row, _ in counted
    )
    out["saved-date late share upper bound"] = (
        f"{100 * saved_late_upper / len(counted):.1f}%"
    )

    units = files.read_csv(r.RESULTS / "timing" / "extracted_units.csv")
    linked_rows = [row for row in units if row["in_cohort"] == "1"]
    unlinked_rows = [row for row in units if row["in_cohort"] == "0"]
    toc_only = [row for row in unlinked_rows if row["table_of_contents_only"] == "1"]
    two_win = [
        row
        for row in unlinked_rows
        if row["table_of_contents_only"] != "1" and row["windows_assigned"] == "2"
    ]
    rest_unlinked = [
        row
        for row in unlinked_rows
        if row["table_of_contents_only"] != "1" and row["windows_assigned"] != "2"
    ]
    before_first = [
        row for row in rest_unlinked if row["status"] == "before_first_diff"
    ]
    after_last = [
        row for row in rest_unlinked if row["effective_after_last_snapshot"] == "1"
    ]
    no_date = [
        row
        for row in rest_unlinked
        if row["status"] == "after_last_diff"
        and row["effective_after_last_snapshot"] == ""
    ]
    remaining = [
        row
        for row in rest_unlinked
        if row["status"] == "no_assignment_possible"
        or (
            row["status"] == "after_last_diff"
            and row["effective_after_last_snapshot"] == "0"
        )
    ]
    section4: dict[str, str] = {
        "reviewed units": str(len(units)),
        "linked": str(len(linked_rows)),
        "linked share": f"{100 * len(linked_rows) / len(units):.1f}%",
        "unlinked": str(len(unlinked_rows)),
        "unlinked, before the first snapshot": str(len(before_first)),
        "unlinked, take effect after the last snapshot": str(len(after_last)),
        "unlinked, changed only the Civil Code table of contents": str(len(toc_only)),
        "unlinked, spanned two statute windows": str(len(two_win)),
        "unlinked, no effective date": str(len(no_date)),
        "unlinked, remaining examined": str(len(remaining)),
    }
    for law in LAWS:
        section4[f"{law}: linked units"] = str(
            sum(row["law"] == law for row in linked_rows)
        )

    checks = files.read_csv(r.RESULTS / "timing" / "checks_per_year.csv")
    table2 = {
        f"{row['year']}: checks, median distance, longest gap": ", ".join(
            (
                row["checks"],
                f"{float(row['median_days_between_checks']):g}",
                row["longest_gap_days_between_checks"] or "-",
            )
        )
        for row in checks
    }
    return {
        "Section 4 and Figure 4": section4,
        "Section 5.1, Figure 5 and Appendix A": out,
        "Table 2": table2,
    }


def _delays(late: list[dict[str, str]]) -> dict[str, str]:
    shortest, longest, saved_longest = [], [], []
    for row in late:
        effective = date.fromisoformat(row[EFFECTIVE])
        built = datetime.fromisoformat(row["first_build_stamp"]).date()
        check = _utc(row["last_check_before_retrieval_utc"]).astimezone(BERLIN).date()
        saved = _saved_date(row)
        shortest.append((check - effective).days)
        longest.append((built - effective).days)
        saved_longest.append((saved - effective).days)
    return {
        "late units, median delay in days": (
            f"{median(shortest):g} to {median(longest):g}"
        ),
        "late units, saved-date median delay upper bound in days": (
            f"{median(saved_longest):g}"
        ),
    }


def _dense(counted: list[tuple[dict[str, str], str]]) -> dict[str, str]:
    """Units whose last check with the old text and first check with the new text are
    at most one day apart."""
    mine = []
    saved_late = 0
    for row, kind in counted:
        old = _utc(row["last_check_before_retrieval_utc"]).astimezone(BERLIN).date()
        new = _utc(row["retrieval_check_utc"]).astimezone(BERLIN).date()
        if (new - old).days <= 1:
            mine.append(kind)
            if new > date.fromisoformat(row[EFFECTIVE]):
                saved_late += 1
    late = mine.count("late")
    return {
        "densely checked units": str(len(mine)),
        "densely checked units, late": f"{late} ({100 * late / len(mine):.1f}%)",
        "densely checked units, saved-date late upper bound": (
            f"{100 * saved_late / len(mine):.1f}%"
        ),
    }
