"""Recompute every number of the paper that comes from the released results.

    python -m analysis.paper               print all numbers
    python -m analysis.paper --check       compare with reference/paper_numbers.json
    python -m analysis.paper --write FILE  write them as JSON

Standard library only. Takes about half a minute, mostly for bootstrap intervals.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from analysis.common import files
from analysis.paper import (
    annotation,
    application,
    higher_cap,
    seed_repeats,
    timing_numbers,
)
from analysis.paper.runs import ROOT

REFERENCE = ROOT / "reference" / "paper_numbers.json"


def compute() -> dict[str, dict[str, str]]:
    return {
        **timing_numbers.numbers(),
        **application.numbers(),
        **higher_cap.numbers(),
        **seed_repeats.numbers(),
        **annotation.numbers(),
    }


def compare(
    found: dict[str, dict[str, str]], expected: dict[str, dict[str, str]]
) -> list[str]:
    """One line per number that is missing or differs."""
    problems = []
    for part in sorted(set(found) | set(expected)):
        left, right = expected.get(part, {}), found.get(part, {})
        for name in sorted(set(left) | set(right)):
            if left.get(name) != right.get(name):
                problems.append(
                    f"{part} | {name}: expected {left.get(name)}, "
                    f"found {right.get(name)}"
                )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--write", type=Path)
    args = parser.parse_args(argv)
    found = compute()
    if args.write:
        files.write_json(args.write, found)
    if args.check:
        problems = compare(found, files.read_json(REFERENCE))
        for line in problems:
            print(line)
        total = sum(len(part) for part in found.values())
        print(f"{total} numbers recomputed, {len(problems)} differences")
        return 1 if problems else 0
    if not args.write:
        for part, values in found.items():
            print(f"\n{part}")
            for name, value in values.items():
                print(f"  {name}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
