"""What direct editing was given to edit, per unit, from the run's decision files.

    python3 analysis/units/build_direct_editing_targets.py --run <dir> --out <csv>

One row per unit, sorted by law, window, document and unit.
Columns:
  targets                      number of elements the unit was asked to rewrite
  skipped_because              why a named section was not used (``section_missing``,
                               ``section_exceeds_bound_without_fitting_element``), or
                               ``no_section_named``; empty otherwise
  whole_sections               targets that are whole sections
  elements_inside_a_section    targets that are a smaller named element inside a section
                               (used when the section is longer than the bound)
  longest_target_characters    characters of the longest target (empty without a target)

Input (read-only): <run>/application/<law>/windows/<window>/direct_edit_decisions.json.
Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

COLUMNS = [
    "law",
    "window",
    "document_id",
    "unit_id",
    "targets",
    "skipped_because",
    "whole_sections",
    "elements_inside_a_section",
    "longest_target_characters",
]


def decisions(run: Path) -> dict[tuple[str, str, str, str], dict]:
    out = {}
    for name in sorted(
        glob.glob(str(run / "application/*/windows/*/direct_edit_decisions.json"))
    ):
        law = name.split("/application/")[1].split("/")[0]
        content = json.loads(Path(name).read_text(encoding="utf-8"))
        window = content["window_key"].split("-", 1)[1]
        for unit in content["units"]:
            key = (law, window, unit["document_id"], unit["unit_id"])
            if key in out:
                raise ValueError(f"unit twice: {key}")
            out[key] = unit
    return out


def row_of(key: tuple[str, str, str, str], unit: dict) -> dict:
    reasons = sorted({item["reason"] for item in unit["skipped"]})
    if len(reasons) > 1:
        raise ValueError(f"more than one skip reason: {key}")
    sizes = [target["characters"] for target in unit["targets"]]
    return dict(
        zip(COLUMNS[:4], key, strict=True),
        targets=len(unit["targets"]),
        skipped_because=reasons[0]
        if reasons
        else unit.get("abstained", "")
        if not unit["targets"]
        else "",
        whole_sections=sum(target["level"] == "section" for target in unit["targets"]),
        elements_inside_a_section=sum(
            target["level"] == "inside_section" for target in unit["targets"]
        ),
        longest_target_characters=max(sizes) if sizes else "",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    found = decisions(args.run)
    order = sorted(found)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(row_of(key, found[key]) for key in order)
    print(f"{len(order)} units")
    return 0


if __name__ == "__main__":
    sys.exit(main())
