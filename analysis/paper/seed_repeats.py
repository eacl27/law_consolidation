"""Seed repeats of the no-planner ablation and direct editing (Table 4).

The run without the dependency planner and direct editing were repeated with sampling
seeds 1 and 2 (``results/units/no_planner_seed1.csv``,
``results/units/node_direct_editing_seed1.csv`` and so on). Each repeat is compared
against the pipeline run with the same seed.
"""

from __future__ import annotations

from analysis.paper import application as app
from analysis.paper import runs as r

PIPELINE = ("qwen_seed0", "qwen_seed1", "qwen_seed2")
CONDITIONS = {
    "no_planner": ("no_planner", "no_planner_seed1", "no_planner_seed2"),
    "node_direct_editing": (
        "node_direct_editing",
        "node_direct_editing_seed1",
        "node_direct_editing_seed2",
    ),
    "direct_editing": (
        "direct_editing",
        "direct_editing_seed1",
        "direct_editing_seed2",
    ),
}
Difference = tuple[float, float, float]


def _text(found: Difference) -> str:
    value, low, high = found
    return f"{app.points(value)} {app.bounds(low, high)}"


def _excludes_zero(found: Difference) -> bool:
    return found[1] > 0 or found[2] < 0


def _repeat(name: str, run: r.Run, by_units: Difference) -> dict[str, str]:
    low, high = run.interval(r.matches)
    return {
        f"{name}: units applied": str(run.count(r.applied)),
        f"{name}: applied": app.percent(run.share(r.applied)),
        f"{name}: units matched": str(run.count(r.matches)),
        f"{name}: matched": app.percent(run.share(r.matches)),
        f"{name}: matched, interval": f"[{app.percent(low)}, {app.percent(high)}]",
        f"{name}: matched, difference to the pipeline with the same seed": _text(
            by_units
        ),
    }


def numbers() -> dict[str, dict[str, str]]:
    out: dict[str, str] = {}
    pipeline = [r.Run(name) for name in PIPELINE]
    out["pipeline: units matched at seeds 0, 1 and 2"] = ", ".join(
        str(run.count(r.matches)) for run in pipeline
    )
    for condition, names in CONDITIONS.items():
        runs = [r.Run(name) for name in names]
        by_units = [
            r.difference(run, reference, r.matches)
            for run, reference in zip(runs, pipeline, strict=True)
        ]
        for name, run, units in zip(names, runs, by_units, strict=True):
            if name in r.SEED_REPEATS:
                out |= _repeat(name, run, units)
        out[f"{condition}: units matched at seeds 0, 1 and 2"] = ", ".join(
            str(run.count(r.matches)) for run in runs
        )
        shares = [run.share(r.matches) for run in runs]
        out[f"{condition}: exact-match range across seeds 0, 1 and 2"] = (
            f"{app.percent(min(shares))} to {app.percent(max(shares))}"
        )
        out[
            f"{condition}: fewer units matched than the pipeline with the same seed"
        ] = ", ".join(
            str(reference.count(r.matches) - run.count(r.matches))
            for run, reference in zip(runs, pipeline, strict=True)
        )
        key_excl = (
            f"{condition}: seeds at which the interval of the unit difference "
            "excludes zero"
        )
        out[key_excl] = f"{sum(map(_excludes_zero, by_units))} of {len(by_units)}"
    return {"Table 4 and Section 5.3, seed repeats": out}


if __name__ == "__main__":
    for part, values in numbers().items():
        print(f"\n{part}")
        for name, value in values.items():
            print(f"  {name}: {value}")
