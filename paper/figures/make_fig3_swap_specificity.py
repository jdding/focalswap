#!/usr/bin/env python3
"""Generate Figure 3: Qilin matched-search and placebo comparisons."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from focalswap_figure_style import FONT, TITLE_COLOR, apply_figure_style


FIG_DIR = Path(__file__).resolve().parent
DATA_DIR = FIG_DIR / "source_data"
REFERENCE = "#667080"
GRID = "#E1E5E9"
TEMPORAL = "#526074"
TAXONOMY = "#55456D"

ORDER = [
    "same_user/all",
    "time_near/all",
    "time_near/<=300s",
    "time_near/<=120s",
    "time_near/<=60s",
    "time_near/<=30s",
    "tax_near/share>=1",
    "tax_near/share>=2",
    "tax_near/share>=3",
    "tax_near/share>=4",
]

LABELS = {
    "same_user/all": "Same user",
    "time_near/all": "All time-near matches",
    "time_near/<=300s": "Within 5 min",
    "time_near/<=120s": "Within 2 min",
    "time_near/<=60s": "Within 1 min",
    "time_near/<=30s": "Within 30 s",
    "tax_near/share>=1": "At least 1 path",
    "tax_near/share>=2": "At least 2 paths",
    "tax_near/share>=3": "At least 3 paths",
    "tax_near/share>=4": "At least 4 paths",
}


def panel_label(ax, label: str, title: str) -> None:
    ax.text(
        0.0,
        1.06,
        f"{label} {title}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=FONT["panel"],
        fontweight="bold",
        color=TITLE_COLOR,
    )


def main() -> None:
    apply_figure_style(GRID)
    with (DATA_DIR / "fig3_swap_specificity.csv").open(newline="") as handle:
        rows = {row["match"]: row for row in csv.DictReader(handle)}
    assert list(rows) == ORDER
    significant = [row for row in rows.values() if float(row["holm_p"]) < 0.05]
    assert [row["match"] for row in significant] == [ORDER[-1]]

    fig, (preference, lift) = plt.subplots(
        1, 2, sharey=True, figsize=(7, 2.88), dpi=300,
        gridspec_kw={"width_ratios": [1, 1.02], "wspace": 0.13},
    )
    y_positions = [10, 9, 8, 7, 6, 5, 3, 2, 1, 0]
    panels = [
        (preference, "half_tie", "half_tie_low", "half_tie_high",
         0.5, (0.477, 0.615), [0.48, 0.50, 0.54, 0.58, 0.61],
         "(a)", "Preference for the original search", "Tie-adjusted preference"),
        (lift, "delta_vs_random_placebo", "delta_low", "delta_high",
         0, (-0.035, 0.145), [-0.03, 0, 0.04, 0.08, 0.12],
         "(b)", "Lift over a random query", "Matched minus random, same instances"),
    ]
    for ax, estimate, low, high, zero, limits, ticks, letter, title, xlabel in panels:
        panel_label(ax, letter, title)
        ax.axvline(zero, color=REFERENCE, lw=0.9, linestyle="--", zorder=0)
        ax.axhline(4, color=GRID, lw=0.8, zorder=0)
        for key, y in zip(ORDER, y_positions):
            row = rows[key]
            x, lo, hi = (float(row[name]) for name in (estimate, low, high))
            assert lo <= x <= hi
            color = TAXONOMY if key.startswith("tax_near/") else TEMPORAL
            filled = row["low_coverage"] != "True"
            ax.plot([lo, hi], [y, y], color=color, lw=1.55, zorder=2)
            ax.scatter(x, y, s=23, edgecolor=color, linewidth=1.05,
                       facecolor=color if filled else "white", zorder=3)
        ax.set(xlim=limits, xticks=ticks, ylim=(-0.6, 11.55), xlabel=xlabel)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if x == 0 else f"{x:.2f}"))
        ax.tick_params(axis="y", length=0, pad=4)
        ax.tick_params(axis="x", length=3, color=REFERENCE)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(REFERENCE)
    labels = {y: LABELS[key] for y, key in zip(y_positions, ORDER)}
    labels[11] = "Same-user and time-near"
    labels[4] = "Taxonomy overlap"
    preference.set_yticks(list(labels), list(labels.values()))
    for tick in preference.get_yticklabels():
        if tick.get_text() in (labels[11], labels[4]):
            tick.set_fontweight("semibold")
    lift.tick_params(axis="y", labelleft=False)
    last = rows[ORDER[-1]]
    lift.text(0.98, 0.42, f"{float(last['coverage']):.1%} coverage",
              transform=lift.get_yaxis_transform(), ha="right", va="bottom",
              fontsize=FONT["note"], color=TAXONOMY)

    fig.subplots_adjust(left=0.193, right=0.99, top=0.83, bottom=0.16)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG_DIR / f"fig3_swap_specificity.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
