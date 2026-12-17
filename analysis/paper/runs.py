"""Per-unit results of every run, and the rates and intervals the paper reports.

A run is one CSV file: one row per amendment unit, 1,862 rows in 149 statute windows.
The runs that the paper reports (Tables 1, 3 and 4) and supplemental ablations are in
``results/units``. Earlier runs on servers that allow whitespace between JSON tokens,
which the paper does not report, are in ``results/whitespace_allowed/units``. A unit is
*applied* when its status is ``applied``. It *matches* when, in addition, target set,
change kind and text equal the reference (``joint_class`` is ``match_all_three``).

Intervals are 95% percentile intervals of a bootstrap that draws statute windows with
replacement within each statute (10,000 draws). A difference draws the same windows for
both runs. The seeds are fixed, so every number is reproducible to the last digit.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from functools import cached_property
from pathlib import Path

from analysis.common import files, keys, stats

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
REPLICATES = 10_000
SEED = 20261113

Row = Mapping[str, str]
Test = Callable[[Row], bool]

# The nine reported rows of Table 1, named after their configurations in configs/.
TITLES = {
    "qwen_seed0": "Pipeline, main run",
    "qwen_seed1": "seed 1",
    "qwen_seed2": "seed 2",
    "gemma4": "Gemma 4 instead of Qwen",
    "no_planner": "no dependency planner",
    "given_targets_enforced": "with reviewed targets",
    "limits_max": "largest token limit",
    "node_direct_editing": "Direct editing",
    "rules": "Rule-based baseline",
}
MAIN = "qwen_seed0"

# Supplemental single-seed runs retained in results/units/ (Appendix B and archive).
SUPPLEMENTAL = {
    "node_direct_editing_val_retry": "Direct editing (with validation revisions)",
    "prior_prompt": "Direct editing (published section prompt)",
    "direct_editing": "Direct editing (JSON section prompt, 16,384-token cap)",
    "direct_editing_long_sections": (
        "Direct editing (JSON section prompt, 131,072-token cap)"
    ),
    "given_targets": "Pipeline with reviewed targets (unrestricted edits)",
    "limits_131072": "Pipeline with 131,072-token cap",
}

# Repeats with seeds 1 and 2 (Table 4, Section 5.3 and Appendix B), paired by seed.
SEED_REPEATS = {
    "node_direct_editing_seed1": "qwen_seed1",
    "node_direct_editing_seed2": "qwen_seed2",
    "direct_editing_seed1": "qwen_seed1",
    "direct_editing_seed2": "qwen_seed2",
    "no_planner_seed1": "qwen_seed1",
    "no_planner_seed2": "qwen_seed2",
}

# Earlier runs on servers that allow whitespace between JSON tokens (not in the paper).
WHITESPACE_ALLOWED = {
    "run01_qwen_seed0": "1: pipeline, seed 0",
    "run02_qwen_seed1": "2: seed 1",
    "run03_qwen_seed2": "3: seed 2",
    "run04_qwen_seed0_a40": "4: seed 0 on two A40 GPUs",
    "run05_no_planner": "5: without the dependency planner",
    "run06_given_targets": "6: with the annotated targets",
    "run07_direct_editing": "7: direct editing",
}


def applied(row: Row) -> bool:
    return row["status"] == "applied"


def matches(row: Row) -> bool:
    return row["joint_class"] == "match_all_three"


def applied_without_match(row: Row) -> bool:
    return applied(row) and not matches(row)


def stopped_at_cap(row: Row) -> bool:
    """Not applied because a model call of the unit reached its output cap."""
    return not applied(row) and (
        row["limit_kind"] == "output_cap" or "output_cap" in row["status_reason"]
    )


class Run:
    """One run: the rows of its table, by unit key."""

    def __init__(self, name: str, rows: list[dict[str, str]] | None = None) -> None:
        self.name = name
        folder = "whitespace_allowed/units" if name in WHITESPACE_ALLOWED else "units"
        source = rows or files.read_csv(RESULTS / folder / f"{name}.csv")
        self.units = keys.index_units(source)
        if len(self.units) != len(source):
            raise ValueError(f"{name}: a unit occurs twice")

    def __len__(self) -> int:
        return len(self.units)

    def count(self, test: Test) -> int:
        return sum(1 for row in self.units.values() if test(row))

    def share(self, test: Test) -> float:
        return self.count(test) / len(self)

    @cached_property
    def windows(self) -> dict[tuple[str, str], list[keys.UnitKey]]:
        out: dict[tuple[str, str], list[keys.UnitKey]] = {}
        for key in self.units:
            out.setdefault((key[0], key[1]), []).append(key)
        return out

    def interval(self, test: Test, seed: int = SEED) -> tuple[float, float]:
        """Interval of the share of units that pass the test."""
        return _interval(self, lambda key: test(self.units[key]), seed)


def difference(
    run: Run, reference: Run, test: Test, seed: int = SEED + 1
) -> tuple[float, float, float]:
    """Share of ``run`` minus share of ``reference``, with its paired interval."""
    if set(run.units) != set(reference.units):
        raise ValueError(f"{run.name} and {reference.name} cover different units")

    def value(key: keys.UnitKey) -> int:
        return int(test(reference.units[key])) - int(test(run.units[key]))

    low, high = _interval(run, value, seed)
    return run.share(test) - reference.share(test), -high, -low


def _interval(
    run: Run, value: Callable[[keys.UnitKey], int], seed: int
) -> tuple[float, float]:
    size = {window: len(unit_keys) for window, unit_keys in run.windows.items()}
    total = {w: sum(int(value(k)) for k in ks) for w, ks in run.windows.items()}

    def statistic(sample: list[tuple[str, str]]) -> float:
        return sum(total[w] for w in sample) / sum(size[w] for w in sample)

    strata = {window: window[0] for window in size}
    return stats.cluster_bootstrap_interval(size, statistic, REPLICATES, seed, strata)


def first_failure(run: Run) -> dict[str, int]:
    """Where the units of a run ended: the rows of Table 3. A unit counts once."""
    out: Counter[str] = Counter()
    for row in run.units.values():
        out[_outcome(row)] += 1
    return dict(out)


def _outcome(row: Row) -> str:
    if applied(row):
        return {
            "match_all_three": "match",
            "target_set_nonexact": "target set",
            "kind_mismatch": "change kind",
        }.get(row["joint_class"], "text")
    if stopped_at_cap(row):
        return "output cap"
    return {
        "validation": "validation",
        "dependency_planner": "dependency planner",
        "no_plan": "plan refused",
    }.get(row["abstain_family"], "other")
