"""Golden tests of analysis.common.stats.

The fixture holds, for 50 statute windows, the units, the matches of two runs and the
applied units of one of them. The expected values were computed once with the seeds and
the 10,000 draws that the paper uses. The statistics depend on the units only through
these per-window counts.
"""

from __future__ import annotations

from analysis.common import stats

# (law, window, units, matches of run A, matches of run B, applied units of run A)
WINDOWS = [
    ("bgb", "2019-12-02__2020-01-10", 1, 1, 1, 1),
    ("bgb", "2021-04-10__2021-05-22", 1, 0, 0, 0),
    ("bgb", "2021-05-22__2021-06-11", 6, 2, 2, 6),
    ("bgb", "2021-06-11__2021-06-19", 3, 2, 2, 3),
    ("bgb", "2021-07-07__2021-07-08", 5, 1, 0, 4),
    ("bgb", "2021-12-30__2022-01-01", 40, 16, 13, 23),
    ("bgb", "2022-01-28__2022-03-01", 1, 0, 0, 1),
    ("bgb", "2022-07-06__2022-07-22", 4, 2, 1, 4),
    ("bgb", "2022-10-22__2022-11-15", 1, 0, 0, 1),
    ("bgb", "2023-03-21__2023-07-01", 2, 1, 1, 1),
    ("bgb", "2023-11-07__2023-12-15", 1, 0, 0, 1),
    ("bgb", "2023-12-30__2024-01-01", 12, 6, 6, 9),
    ("bgb", "2024-01-01__2024-05-14", 2, 0, 0, 1),
    ("bgb", "2024-10-17__2024-10-29", 1, 1, 1, 1),
    ("bgb", "2024-10-29__2025-01-01", 23, 15, 13, 20),
    ("estg", "2019-06-13__2019-07-02", 2, 2, 2, 2),
    ("estg", "2020-06-27__2020-06-30", 6, 0, 1, 3),
    ("estg", "2020-06-30__2020-07-02", 16, 13, 10, 13),
    ("estg", "2020-10-21__2020-12-10", 1, 0, 0, 1),
    ("estg", "2021-03-18__2021-05-18", 2, 0, 1, 2),
    ("estg", "2021-06-03__2021-06-09", 48, 23, 24, 33),
    ("estg", "2021-06-09__2021-06-26", 19, 3, 4, 10),
    ("estg", "2021-08-12__2022-01-01", 26, 19, 16, 20),
    ("estg", "2022-06-23__2022-06-24", 1, 1, 0, 1),
    ("estg", "2022-12-23__2022-12-29", 1, 1, 1, 1),
    ("estg", "2023-10-01__2023-12-15", 12, 2, 1, 5),
    ("estg", "2023-12-15__2023-12-28", 2, 2, 2, 2),
    ("estg", "2023-12-28__2024-01-01", 39, 20, 20, 32),
    ("estg", "2024-01-06__2024-01-09", 4, 2, 2, 3),
    ("estg", "2024-04-09__2024-10-30", 9, 2, 2, 5),
    ("estg", "2024-12-06__2024-12-10", 77, 38, 34, 60),
    ("estg", "2024-12-18__2024-12-20", 3, 3, 3, 3),
    ("estg", "2025-07-10__2025-07-19", 6, 4, 4, 5),
    ("hgb", "2020-01-10__2020-06-30", 1, 0, 1, 0),
    ("hgb", "2020-06-30__2020-08-20", 31, 18, 19, 26),
    ("hgb", "2021-07-01__2021-08-02", 3, 2, 2, 3),
    ("hgb", "2021-08-02__2021-09-23", 9, 3, 3, 7),
    ("hgb", "2022-06-23__2022-08-01", 95, 47, 43, 65),
    ("hgb", "2024-04-17__2024-12-28", 1, 1, 1, 1),
    ("hgb", "2024-12-28__2025-01-01", 11, 11, 11, 11),
    ("stgb", "2019-06-10__2019-07-02", 9, 4, 2, 9),
    ("stgb", "2020-07-17__2020-09-01", 1, 0, 1, 0),
    ("stgb", "2021-01-01__2021-03-18", 4, 1, 0, 2),
    ("stgb", "2021-04-07__2021-07-01", 24, 3, 3, 15),
    ("stgb", "2021-07-07__2021-10-05", 6, 4, 4, 5),
    ("stgb", "2022-07-20__2022-08-01", 1, 0, 1, 0),
    ("stgb", "2023-06-25__2023-10-01", 15, 4, 3, 9),
    ("stgb", "2023-10-01__2024-02-01", 2, 2, 2, 2),
    ("stgb", "2024-02-01__2024-04-01", 4, 2, 3, 4),
    ("stgb", "2024-04-01__2024-06-18", 3, 1, 1, 2),
]
SEED = 20261113
REPLICATES = 10000

COUNTS = {(law, window): rest for law, window, *rest in WINDOWS}
STRATA = {key: key[0] for key in COUNTS}


def share(column: int):
    def statistic(sample):
        units = sum(COUNTS[w][0] for w in sample)
        return sum(COUNTS[w][column] for w in sample) / units

    return statistic


def difference(sample):
    units = sum(COUNTS[w][0] for w in sample)
    return sum(COUNTS[w][1] - COUNTS[w][2] for w in sample) / units


def test_fixture_totals():
    assert len(COUNTS) == 50
    assert sum(c[0] for c in COUNTS.values()) == 597
    assert sum(c[1] for c in COUNTS.values()) == 285
    assert sum(c[2] for c in COUNTS.values()) == 267


def test_match_share_intervals():
    m = stats.cluster_bootstrap_interval(COUNTS, share(1), REPLICATES, SEED, STRATA)
    p = stats.cluster_bootstrap_interval(COUNTS, share(2), REPLICATES, SEED, STRATA)
    assert m == (0.4166666666666667, 0.5350734094616639)
    assert p == (0.3914285714285714, 0.5042881646655232)


def test_applied_share_interval():
    applied = stats.cluster_bootstrap_interval(
        COUNTS, share(3), REPLICATES, SEED + 1, STRATA
    )
    assert applied == (0.6906854130052724, 0.782051282051282)


def test_paired_difference_interval():
    low_high = stats.cluster_bootstrap_interval(
        COUNTS, difference, REPLICATES, SEED + 1, STRATA
    )
    assert low_high == (0.005172413793103448, 0.052)


def test_percentile_interval_uses_floor_index():
    values = list(range(10000))
    assert stats.percentile_interval(values) == (249, 9749)
    assert stats.percentile_interval([]) == (None, None)


def test_bootstrap_skips_none_statistics():
    clusters = {"a": 1, "b": 2}
    low, high = stats.cluster_bootstrap_interval(
        clusters, lambda s: None if "a" in s else 1.0, 50, 7
    )
    assert (low, high) == (1.0, 1.0)


def test_resample_clusters_is_reproducible_and_stratified():
    first = list(stats.resample_clusters(COUNTS, 3, SEED, STRATA))
    second = list(stats.resample_clusters(COUNTS, 3, SEED, STRATA))
    assert first == second
    for sample in first:
        assert [w[0] for w in sample] == [w[0] for w in sorted(COUNTS)]
