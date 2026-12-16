"""The seed repeats of direct editing and of the run without the dependency planner."""

from __future__ import annotations

import pytest

from analysis.paper import runs as r
from analysis.paper import seed_repeats


@pytest.mark.parametrize("name", sorted(r.SEED_REPEATS))
def test_a_repeat_is_compared_with_the_pipeline_of_its_seed(name):
    seed = name[-1]
    assert r.SEED_REPEATS[name] == f"qwen_seed{seed}"
    condition = name.removesuffix(f"_seed{seed}")
    assert seed_repeats.CONDITIONS[condition][int(seed)] == name
    assert seed_repeats.PIPELINE[int(seed)] == r.SEED_REPEATS[name]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_run_without_the_planner_replays_the_plans_of_its_pipeline_run(seed):
    planner_off = r.Run(seed_repeats.CONDITIONS["no_planner"][seed])
    pipeline = r.Run(seed_repeats.PIPELINE[seed])
    for key, row in planner_off.units.items():
        assert row["n_plan_ops"] == pipeline.units[key]["n_plan_ops"]


def test_an_interval_that_spans_zero_does_not_exclude_it():
    assert not seed_repeats._excludes_zero((-0.02, -0.05, 0.007))
    assert seed_repeats._excludes_zero((-0.049, -0.078, -0.023))
    assert seed_repeats._excludes_zero((0.03, 0.01, 0.05))
