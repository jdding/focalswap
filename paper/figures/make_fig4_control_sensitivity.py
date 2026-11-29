#!/usr/bin/env python3
"""Plot signed search contributions and the paired full-history gaps."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from focalswap_figure_style import FONT, TITLE_COLOR, apply_figure_style

FIG_DIR = Path(__file__).resolve().parent
DATA_DIR = FIG_DIR / "source_data"

MASK = ("#185988", "o")
PROFILE = ("#526074", "s")
MATCH = ("#A23A40", "^")
PAIRED = ("#9A4E09", "D")
REFERENCE = "#667080"
GRID = "#E1E5E9"

CONTROLS = {
    "C0 neutral-mask": (MASK, 0.24, "Mask"),
    "C1 profile-prioritized donor": (PROFILE, 0.00, "Profile-prioritized"),
    "C2 category/profile-matched donor": (MATCH, -0.24, "Matched"),
}


def read_rows(filename: str) -> list[dict[str, str]]:
    with (DATA_DIR / filename).open(newline="") as handle:
        return list(csv.DictReader(handle))


def point_range(ax, row, y, style, prefix="", prominent=False):
    start, end = (float(row[f"{prefix}ci_{bound}_x1e3"]) for bound in ("low", "high"))
    estimate = float(row[f"{prefix}estimate_x1e3"])
    assert start <= estimate <= end
    color, marker = style
    ax.plot([start, end], [y, y], color=color, lw=2.1 if prominent else 1.45,
            solid_capstyle="round", zorder=2)
    ax.scatter(estimate, y, s=28 if prominent else 22, marker=marker,
               color=color, edgecolor="white", linewidth=0.45, zorder=3)


def style_axis(ax, ticks, limits, labels, title, detail):
    y_positions = list(range(len(labels) - 1, -1, -1))
    for y in y_positions[:-1]:
        ax.axhline(y - 0.5, color=GRID, lw=0.6, zorder=0)
    ax.axvline(0, color=REFERENCE, lw=0.85, zorder=1)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(REFERENCE)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", length=3, color=REFERENCE)
    ax.set_xlim(limits)
    ax.set_xticks(ticks)
    ax.set_ylim(-0.55, len(labels) - 0.45)
    ax.set_yticks(y_positions, labels)
    ax.text(0, 1.20, title, transform=ax.transAxes, va="bottom",
            fontsize=FONT["panel"], fontweight="bold", color=TITLE_COLOR)
    ax.text(0, 1.075, detail, transform=ax.transAxes, va="bottom",
            fontsize=FONT["base"], color="#303A45")


def main() -> None:
    apply_figure_style(GRID)
    latest = read_rows("table3_checkpoint_summary.csv")
    full = [r for r in read_rows("fig4_control_sensitivity.csv") if r["panel"] == "control"]
    assert [r["checkpoint"] for r in latest] == ["SESRec", "UniSAR S1", "UniSAR S2", "UniSAR S3"]
    assert len(full) == 12
    assert all(r["ranking_rows"] == "66139" for r in full)

    fig, (focal, history, paired) = plt.subplots(
        1, 3, figsize=(7.0, 2.24), dpi=300,
        gridspec_kw={"width_ratios": [1.15, 1.22, 0.95], "wspace": 0.38},
    )
    seeds = ["Seed 1", "Seed 2", "Seed 3"]
    style_axis(focal, [-1, -0.5, 0, 0.5, 1], (-1.03, 1.03),
               ["SESRec"] + [f"UniSAR {s.lower()}" for s in seeds],
               "(a) Latest episode", "Primary intervals cross zero")
    for y, row in zip(range(3, -1, -1), latest):
        point_range(focal, row, y + (0.13 if y < 3 else 0), MASK, "latest_c0_")
        if row["latest_c2_estimate_x1e3"]:
            point_range(focal, row, y - 0.13, MATCH, "latest_c2_")

    style_axis(history, [-2, 0, 2, 4, 6], (-2.75, 7.15), seeds,
               "(b) Full search history", "Estimates depend on the control")
    style_axis(paired, [0, 2, 4, 6, 8], (-0.35, 8.35), [""] * len(seeds),
               "(c) Mask − matched", "All 97.5% intervals above zero")
    for y, seed in zip(range(2, -1, -1), ("S1", "S2", "S3")):
        for condition, (style, offset, _) in CONTROLS.items():
            row = next(r for r in full if r["seed_label"] == seed and r["condition"] == condition)
            point_range(history, row, y + offset, style)
        gap = next(r for r in full if r["seed_label"] == seed and
                   r["condition"] == "paired C0-C2 difference")
        assert float(gap["ci_low_x1e3"]) > 0
        point_range(paired, gap, y, PAIRED, prominent=True)

    for ax in (focal, history, paired):
        ax.set_xlabel(r"Signed contribution ($10^{-3}$ RR)" if ax is not paired
                      else r"Paired gap ($10^{-3}$ RR)")
    handles = [
        Line2D([0], [0], color=color, marker=marker, markersize=4.3, lw=1.4, label=label)
        for (color, marker), _, label in CONTROLS.values()
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.0),
               ncol=3, frameon=False, handlelength=1.45,
               columnspacing=1.15, handletextpad=0.4)
    fig.subplots_adjust(left=0.125, right=0.99, top=0.66, bottom=0.22)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(FIG_DIR / f"fig4_control_sensitivity.{extension}")
    plt.close(fig)


if __name__ == "__main__":
    main()
