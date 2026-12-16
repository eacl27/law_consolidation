"""Cluster bootstrap of the analysis scripts.

The clusters are the statute windows. They are sorted and grouped by stratum (the
statute) in order of first appearance. Each replicate draws, for every cluster of every
group, one cluster of the same group with ``random.Random(seed).choice``. The interval
is ``(v[int(0.025 * (n - 1))], v[int(0.975 * (n - 1))])`` of the n sorted replicate
values; a statistic of None is skipped. The seed fixes every interval to the last digit.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from typing import Any

Statistic = Callable[[list[Any]], float | None]


def resample_clusters(
    clusters: Iterable[Any],
    replicates: int,
    seed: int,
    strata: Mapping[Any, Hashable] | None = None,
) -> Iterator[list[Any]]:
    """Yield `replicates` bootstrap samples of clusters, drawn with replacement.

    The clusters are sorted. Without strata a sample has as many clusters as the input;
    with strata, as many per stratum as the stratum has, all drawn from that stratum.
    """
    rng = random.Random(seed)
    groups: dict[Hashable, list[Any]] = defaultdict(list)
    for key in sorted(clusters):
        groups[strata[key] if strata else None].append(key)
    for _ in range(replicates):
        yield [rng.choice(group) for group in groups.values() for _ in group]


def percentile_floor(sorted_values: Sequence[Any], q: float) -> Any:
    """The value at index int(q * (n - 1)) of an ascending sequence."""
    return sorted_values[int(q * (len(sorted_values) - 1))]


def percentile_interval(
    values: Iterable[Any], low: float = 0.025, high: float = 0.975
) -> tuple[Any, Any]:
    """(low, high) floor percentiles of the values; (None, None) for no values."""
    ordered = sorted(values)
    if not ordered:
        return None, None
    return percentile_floor(ordered, low), percentile_floor(ordered, high)


def cluster_bootstrap_interval(
    clusters: Iterable[Any],
    statistic: Statistic,
    replicates: int,
    seed: int,
    strata: Mapping[Any, Hashable] | None = None,
) -> tuple[Any, Any]:
    """95 % percentile interval of statistic(sample) over cluster bootstrap samples.

    A replicate whose statistic is None (no unit of a class in the sample) is skipped.
    """
    draws = (
        statistic(sample)
        for sample in resample_clusters(clusters, replicates, seed, strata)
    )
    return percentile_interval(value for value in draws if value is not None)
