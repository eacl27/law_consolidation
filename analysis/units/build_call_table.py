"""Table of the model calls of a run, from the run's telemetry.

One row per call to the model: the step, how the call ended, the output tokens, the cap
that the request carried, the request the call belongs to (a request is sent again after
a server error or a reply in the wrong format) and whether the reply is the one the
pipeline accepted for that request.

    python3 analysis/units/build_call_table.py --run <run_dir> --out <file.csv>

Columns:
  step                      planning, rewriting or reflection
  ending                    finished, token cap (reached cap) or server error
  output_tokens             empty for a server error
  requested_output_tokens   the cap sent with the call
  request                   number of the request in the run, in order of its first call
  accepted                  1 for the last finished reply of a request that ended with
                            success, otherwise 0

Input (read-only): <run>/application/telemetry/*.jsonl. Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

STEPS = {
    "step1_plan": "planning",
    "canonical_apply_rewrite": "rewriting",
    "canonical_apply_rewrite_reflect": "reflection",
}
ENDINGS = {"stop": "finished", "length": "token cap"}
COLUMNS = [
    "step",
    "ending",
    "output_tokens",
    "requested_output_tokens",
    "request",
    "accepted",
]


def rows_of(run: Path) -> list[dict]:
    events = []
    for name in sorted(glob.glob(str(run / "application/telemetry/*.jsonl"))):
        with open(name, encoding="utf-8") as stream:
            events += [json.loads(line) for line in stream if line.strip()]
    events.sort(key=lambda event: event["sequence"])
    outcome = {
        e["request_id"]: e.get("logical_outcome")
        for e in events
        if e["event"] == "terminal"
    }
    number: dict[str, int] = {}
    rows: list[dict] = []
    last_finished: dict[str, dict] = {}
    for event in events:
        if event["event"] == "success":
            ending = ENDINGS[event["response_metadata"]["finish_reason"]]
        elif (
            event["event"] == "error"
            and event.get("error_type") == "InternalServerError"
        ):
            ending = "server error"
        else:
            continue
        request = event["request_id"]
        row = {
            "step": STEPS[event["stage"]],
            "ending": ending,
            "output_tokens": (event.get("token_counts") or {}).get("output_tokens", "")
            if ending != "server error"
            else "",
            "requested_output_tokens": event.get("requested_output_tokens", ""),
            "request": number.setdefault(request, len(number) + 1),
            "accepted": 0,
        }
        rows.append(row)
        if ending == "finished":
            last_finished[request] = row
    for request, row in last_finished.items():
        if outcome.get(request) == "success":
            row["accepted"] = 1
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = rows_of(args.run)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    n_req = len({row["request"] for row in rows})
    n_acc = sum(row["accepted"] for row in rows)
    print(f"{len(rows)} calls, {n_req} requests, {n_acc} accepted replies")
    return 0


if __name__ == "__main__":
    sys.exit(main())
