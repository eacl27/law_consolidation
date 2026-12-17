"""The released results give the numbers of the paper."""

from __future__ import annotations

import csv

import pytest

from analysis.common import files
from analysis.paper import application, timing_numbers
from analysis.paper import runs as r
from analysis.paper.__main__ import REFERENCE, compare, compute


def test_every_number_of_the_paper_is_reproduced():
    assert compare(compute(), files.read_json(REFERENCE)) == []


def test_a_changed_number_is_reported():
    expected = files.read_json(REFERENCE)
    found = {part: dict(values) for part, values in expected.items()}
    found["Table 1"]["gemma4: units matched"] = "1"
    problems = compare(found, expected)
    assert len(problems) == 1 and "gemma4: units matched" in problems[0]


@pytest.mark.parametrize(
    "name",
    sorted((*r.TITLES, *r.SUPPLEMENTAL, *r.SEED_REPEATS, *r.WHITESPACE_ALLOWED)),
)
def test_every_run_covers_the_same_units_once(name):
    run = r.Run(name)
    assert len(run) == 1862
    assert len(run.windows) == 149
    assert set(run.units) == set(r.Run(r.MAIN).units)


def test_every_unit_has_exactly_one_outcome():
    for name in (
        "qwen_seed0",
        "given_targets_enforced",
        "limits_max",
        "node_direct_editing",
        "node_direct_editing_val_retry",
        "prior_prompt",
        "gemma4",
        "run01_qwen_seed0",
    ):
        assert sum(r.first_failure(r.Run(name)).values()) == 1862


def test_the_interval_is_reproducible_and_contains_the_rate():
    run = r.Run("qwen_seed0")
    low, high = run.interval(r.matches)
    assert low < run.share(r.matches) < high
    assert (low, high) == run.interval(r.matches)


def test_the_difference_of_a_run_to_itself_is_zero():
    run = r.Run("rules")
    assert r.difference(run, run, r.matches) == (0.0, 0.0, 0.0)


def test_retroactive_units_are_left_out_of_the_timing():
    with (r.RESULTS / "timing" / "unit_timing.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    kinds = [timing_numbers.classify(row) for row in rows]
    assert kinds.count(None) == 86
    assert set(kinds) == {None, "on time", "late", "undetermined"}


def test_points_never_print_a_negative_zero():
    assert application.points(-0.0001) == "0.0"
    assert application.points(0.0134) == "+1.3"
