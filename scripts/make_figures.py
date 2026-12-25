#!/usr/bin/env python3
"""Draw the three figures the report refers to, from the per-fold numbers it wrote.

Figures are built from ``results/folds_<source>.csv`` rather than by re-running the
models, so a figure and the table beside it can never disagree.

    python scripts/make_figures.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from agpatho.data import DEFAULT_SOURCE, FEATURES  # noqa: E402
from agpatho.models import HEADLINE_MODEL  # noqa: E402

# Validated categorical slots 1-3 on a white surface. Three is the all-pairs cap, and
# three is all these figures need. Text never wears a series colour.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_SOFT = "#191919", "#666666"
GRID = "#e4e4e4"
SURFACE = "#ffffff"

CHANCE = 0.5


def style_axes(ax, xlabel: str | None = None) -> None:
    """Recessive grid and axes; the data is the only thing with weight."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, labelsize=9, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.yaxis.grid(False)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_SOFT, fontsize=9, labelpad=8)


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path}")


def figure_feature_sets(folds: pd.DataFrame, out: Path) -> None:
    """How much of the score needs AlphaGenome at all."""
    order = ["positional", "alphagenome", "combined"]
    names = {
        "positional": "Positional annotation\n(no model output)",
        "alphagenome": "AlphaGenome scores",
        "combined": "AlphaGenome\n+ positional",
    }
    metrics = [("f1", "F1", BLUE), ("average_precision", "Avg. precision", ORANGE),
               ("roc_auc", "ROC AUC", AQUA)]
    subset = folds[(folds.model == HEADLINE_MODEL) & (folds.split == "gene")]

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    height = 0.26
    positions = range(len(order))
    for offset, (metric, label, colour) in enumerate(metrics):
        values = [subset[subset.feature_set == fs][metric].mean() for fs in order]
        ys = [p + (offset - 1) * height for p in positions]
        bars = ax.barh(ys, values, height=height - 0.03, color=colour,
                       label=label, zorder=3)
        for bar, value in zip(bars, values):
            # Relief rule: every bar carries its value, so identity never rests on hue.
            ax.text(value + 0.008, bar.get_y() + bar.get_height() / 2, f"{value:.3f}",
                    va="center", ha="left", fontsize=8.5, color=INK)

    ax.axvline(CHANCE, color=INK_SOFT, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
    ax.text(CHANCE + 0.008, len(order) - 0.38, "chance", fontsize=8.5, color=INK_SOFT,
            va="center", ha="left")
    ax.set_yticks(list(positions))
    ax.set_yticklabels([names[fs] for fs in order], color=INK, fontsize=9.5)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(len(order) - 0.25, -0.5)
    style_axes(ax, f"{HEADLINE_MODEL}, five folds held out by gene")
    ax.set_title("AlphaGenome scores vs. annotation that needs no model",
                 color=INK, fontsize=12, pad=14, loc="left")
    legend = ax.legend(frameon=False, loc="lower right", fontsize=9, ncol=3,
                       bbox_to_anchor=(1.0, -0.26))
    for text in legend.get_texts():
        text.set_color(INK_SOFT)
    save(fig, out / "feature_sets.png")


def figure_split_comparison(folds: pd.DataFrame, out: Path) -> None:
    """Whether holding out whole genes changes anything.

    Paired bars rather than a dumbbell: the two values coincide so closely that plotted
    as dots one hides the other, which reads as a drawing error instead of as the
    result. The error bars carry the real argument — every change is far inside the
    fold-to-fold spread.
    """
    subset = folds[folds.feature_set == "alphagenome"]
    models = [m for m in subset.model.unique() if m != "Stratified baseline"]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    height = 0.34

    for offset, (split, label, colour) in enumerate(
        [("random", "Random split", BLUE), ("gene", "Held out by gene", ORANGE)]
    ):
        values, errors = [], []
        for model in models:
            series = subset[(subset.model == model) & (subset.split == split)].f1
            values.append(series.mean())
            errors.append(series.std(ddof=0))
        ys = [i + (offset - 0.5) * height for i in range(len(models))]
        ax.barh(ys, values, height=height - 0.04, color=colour, label=label, zorder=3)
        ax.errorbar(values, ys, xerr=errors, fmt="none", ecolor=INK_SOFT,
                    elinewidth=1.1, capsize=2.5, zorder=4)
        for y, value, error in zip(ys, values, errors):
            ax.text(value + error + 0.012, y, f"{value:.3f}", va="center", ha="left",
                    fontsize=8.5, color=INK)

    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, color=INK, fontsize=9.5)
    ax.set_xlim(0, 0.82)
    ax.invert_yaxis()
    style_axes(ax, "F1 ± SD over five folds, AlphaGenome scores only")
    ax.set_title("Holding out whole genes does not change the score",
                 color=INK, fontsize=12, pad=14, loc="left")
    legend = ax.legend(frameon=False, loc="lower right", fontsize=9, ncol=2,
                       bbox_to_anchor=(1.0, -0.26))
    for text in legend.get_texts():
        text.set_color(INK_SOFT)
    save(fig, out / "split_comparison.png")


def figure_single_scores(folds: pd.DataFrame, out: Path) -> None:
    """Which of the five scores carries the signal. One series, so one colour."""
    subset = folds[(folds.model == HEADLINE_MODEL) & (folds.split == "gene")]
    rows = []
    for name in FEATURES:
        values = subset[subset.feature_set == f"single:{name}"].roc_auc
        if len(values):
            rows.append((name, values.mean(), values.std(ddof=0)))
    rows.sort(key=lambda row: row[1])

    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    ys = list(range(len(rows)))
    # Dots, not bars: the informative range is 0.5 to 1, and a bar chart whose axis
    # starts at 0.5 draws lengths that are not proportional to the values.
    ax.errorbar([r[1] for r in rows], ys, xerr=[r[2] for r in rows], fmt="none",
                ecolor=INK_SOFT, elinewidth=1.2, capsize=3, zorder=3)
    ax.scatter([r[1] for r in rows], ys, s=90, color=BLUE, zorder=4,
               edgecolors=SURFACE, linewidths=1.5)
    for y, (_, value, sd) in zip(ys, rows):
        ax.text(value + sd + 0.012, y, f"{value:.3f}", va="center", ha="left",
                fontsize=8.5, color=INK)

    ax.axvline(CHANCE, color=INK_SOFT, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
    ax.text(CHANCE + 0.006, len(rows) - 0.42, "chance", fontsize=8.5, color=INK_SOFT,
            va="center", ha="left")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], color=INK, fontsize=9.5,
                       fontfamily="monospace")
    ax.set_xlim(0.46, 0.80)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    style_axes(ax, f"ROC AUC ± SD over five folds, {HEADLINE_MODEL}, held out by gene")
    ax.set_title("One of the five scores carries nearly all of the signal",
                 color=INK, fontsize=12, pad=14, loc="left")
    save(fig, out / "single_scores.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--results", type=Path, default=REPO / "results")
    args = parser.parse_args()

    folds_path = args.results / f"folds_{args.source}.csv"
    if not folds_path.exists():
        print(f"{folds_path} not found. Run scripts/run_benchmark.py first.",
              file=sys.stderr)
        return 1
    folds = pd.read_csv(folds_path)
    out = args.results / "figures"
    figure_feature_sets(folds, out)
    figure_split_comparison(folds, out)
    figure_single_scores(folds, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
