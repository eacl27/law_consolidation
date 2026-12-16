"""Draw Figure 4: timeliness by the end of the effective day, per statute.

    python -m analysis.paper.figure_timeliness timeliness.pdf

Needs matplotlib, which is not part of the locked environment.
"""

from __future__ import annotations

import sys
from collections import Counter

from analysis.common import files
from analysis.paper import runs as r
from analysis.paper.timing_numbers import classify

STATUTES = (
    ("bgb", "Civil Code", "#0072B2"),
    ("stgb", "Criminal Code", "#D55E00"),
    ("estg", "Income Tax Act", "#009E73"),
    ("hgb", "Commercial Code", "#CC79A7"),
)
GROUPS = ("on time", "late", "undetermined")


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    import matplotlib

    matplotlib.use("pdf")
    from matplotlib import pyplot

    rows = files.read_csv(r.RESULTS / "timing" / "unit_timing.csv")
    counts: Counter[tuple[str, str]] = Counter()
    for row in rows:
        kind = classify(row)
        if kind:
            counts[(row["law"], kind)] += 1
    figure, axes = pyplot.subplots(figsize=(7.3, 4.7))
    for index, (law, title, colour) in enumerate(STATUTES):
        total = sum(counts[(law, kind)] for kind in GROUPS)
        x = [group + (index - 1.5) * 0.24 for group in range(len(GROUPS))]
        shares = [100 * counts[(law, kind)] / total for kind in GROUPS]
        axes.bar(x, shares, width=0.15, color=colour, label=title, zorder=2)
        for at, share, kind in zip(x, shares, GROUPS, strict=True):
            label = f"{counts[(law, kind)]}/{total}\n{share:.1f}%"
            axes.annotate(label, (at, share), ha="center", va="bottom", fontsize=8)
    everything = sum(counts.values())
    ticks = [
        f"{kind.capitalize()}\n"
        f"{sum(counts[(law, kind)] for law, _, _ in STATUTES):,}/{everything:,}"
        for kind in GROUPS
    ]
    axes.set_xticks(range(len(GROUPS)), ticks)
    axes.set_ylim(0, 100)
    axes.set_ylabel("Amendment units (%)")
    axes.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.1))
    figure.tight_layout()
    figure.savefig(argv[0])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
