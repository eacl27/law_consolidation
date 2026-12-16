"""Numbers of the largest context-allowed token-limit run (Table 1 and Appendix B).

``limits_max`` runs the pipeline of Section 5.2 allowing each call the remainder of the
262,144-token context window after a conservative prompt bound and a 4,096-token margin.
Inputs: ``results/units/limits_max.csv`` and ``results/calls_limits_max.csv``.
"""

from __future__ import annotations

from collections import Counter

from analysis.common import files
from analysis.paper import application as app
from analysis.paper import runs as r

CAP = "limits_max"


def pipeline() -> dict[str, str]:
    main = r.Run(r.MAIN)
    run = r.Run(CAP)
    used = run.count(r.applied)
    stopped = run.count(r.stopped_at_cap)
    out: dict[str, str] = {
        "units applied": str(used),
        "applied": app.percent(run.share(r.applied)),
        "units stopped at a cap": str(stopped),
        "applied excluding cap-stopped units": app.percent(used / (len(run) - stopped)),
        "units matched": str(run.count(r.matches)),
        "matched": app.percent(run.share(r.matches)),
    }
    for name, test in (("applied", r.applied), ("matched", r.matches)):
        value, low, high = r.difference(run, main, test)
        out[f"{name}, difference to the main run"] = (
            f"{app.points(value)} {app.bounds(low, high)}"
        )
    capped_main = [key for key, row in main.units.items() if r.stopped_at_cap(row)]
    out["units stopped at a cap in the main run"] = str(len(capped_main))
    out["units stopped at a cap in the main run, applied"] = str(
        sum(r.applied(run.units[key]) for key in capped_main)
    )
    out["units stopped at a cap in the main run, matched"] = str(
        sum(r.matches(run.units[key]) for key in capped_main)
    )

    calls = files.read_csv(r.RESULTS / f"calls_{CAP}.csv")
    active = [x for x in calls if x["ending"] != "server error"]
    req_caps = [int(x["requested_output_tokens"]) for x in active]
    accepted = [int(x["output_tokens"]) for x in calls if x["accepted"] == "1"]
    hit_cap = [int(x["output_tokens"]) for x in calls if x["ending"] == "token cap"]
    by_step = Counter(x["step"] for x in calls if x["ending"] == "token cap")
    out["requested output token range"] = f"{min(req_caps):,} to {max(req_caps):,}"
    out["longest accepted reply"] = f"{max(accepted):,}"
    out["calls that reached the token cap"] = str(len(hit_cap))
    out["calls at cap, token range"] = f"{min(hit_cap):,} to {max(hit_cap):,}"
    out["calls at cap in rewriting"] = str(by_step["rewriting"])
    out["calls at cap in reflection"] = str(by_step["reflection"])
    return out


def numbers() -> dict[str, dict[str, str]]:
    return {"Appendix B, largest token limit": pipeline()}


if __name__ == "__main__":
    for part, values in numbers().items():
        print(f"\n{part}")
        for name, value in values.items():
            print(f"  {name}: {value}")
