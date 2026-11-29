#!/usr/bin/env python3
"""Generate Figure 2: two-regime FocalSwap main evidence."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from focalswap_figure_style import FONT, TITLE_COLOR, apply_figure_style


FIG_DIR = Path(__file__).resolve().parent
DATA_DIR = FIG_DIR / "source_data"


COLORS = {
    "ink": "#667080",
    "muted": "#64748B",
    "grid": "#E5E7EB",
    "kuai": "#55456D",
    "qilin": "#364A58",
    "neutral": "#667080",
    "gate": "#55456D",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def f(row: dict[str, str], key: str) -> float | None:
    val = row.get(key, "").strip()
    return None if val == "" else float(val)


def fmt3(x: float, _pos: int | None = None) -> str:
    if abs(x) < 0.0005:
        return "0"
    return f"{x:.3f}"


def fmt3_signed(x: float) -> str:
    if abs(x) < 0.0005:
        return "0"
    return f"{x:+.3f}"


def setup_style() -> None:
    apply_figure_style(COLORS["grid"])


def panel_label(ax, label: str, title: str) -> None:
    ax.text(
        0.0,
        1.08,
        f"{label} {title}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=FONT["panel"],
        fontweight="bold",
        color=TITLE_COLOR,
    )


def draw_panel_a(ax, rows: list[dict[str, str]]) -> None:
    panel_label(ax, "(a)", "Routing opportunity")
    y = np.arange(len(rows))[::-1]
    labels = [r["regime"] for r in rows]
    colors = [COLORS["kuai"], COLORS["qilin"]]
    margins = [f(r, "margin_vs_p95") for r in rows]

    ax.axvline(0, color=COLORS["ink"], lw=0.9)
    for yi, row, color, margin in zip(y, rows, colors, margins):
        assert margin is not None
        if row["regime"] == "KuaiSAR":
            ax.scatter([margin], [yi], s=54, color=color, zorder=3, edgecolor="white", linewidth=0.7)
            ax.text(margin + 0.002, yi + 0.10, fmt3_signed(margin), ha="left", va="center", fontsize=FONT["annotation"], color=color)
        else:
            ax.scatter([margin], [yi], s=58, facecolor="white", edgecolor=color, linewidth=1.4, zorder=3)
            ax.text(
                margin - 0.0012,
                yi + 0.12,
                f"p95 {margin:+.4f}",
                ha="right",
                va="center",
                fontsize=FONT["annotation"],
                color=color,
                fontweight="bold",
            )
        if row["regime"] == "Qilin":
            p99_margin = f(row, "margin_vs_p99")
            assert p99_margin is not None
            ax.scatter(
                [p99_margin],
                [yi - 0.22],
                s=32,
                marker="D",
                facecolor="white",
                edgecolor=color,
                linewidth=1.1,
                zorder=4,
            )
            ax.text(
                p99_margin - 0.0048,
                yi - 0.21,
                f"p99 {fmt3_signed(p99_margin)}",
                ha="right",
                va="center",
                fontsize=FONT["note"],
                color=color,
            )

    ax.set_yticks(y, labels)
    ax.set_xlabel("Gain − null threshold (RR)")
    ax.set_xlim(-0.040, 0.010)
    ax.set_xticks([-0.04, -0.02, 0])
    ax.set_ylim(-0.42, 1.34)
    ax.xaxis.set_major_formatter(FuncFormatter(fmt3))


def draw_panel_b(ax, rows: list[dict[str, str]]) -> None:
    panel_label(ax, "(b)", "KuaiSAR swap preference")
    labels = [
        row["contrast"].replace(" source", "").replace("category-broken", "No shared category")
        .replace("same-category", "Shared category")
        for row in rows
    ]
    y = np.arange(len(rows))[::-1]
    color = COLORS["kuai"]
    ax.axvline(0, color=COLORS["ink"], lw=0.9)
    for yi, row in zip(y, rows):
        margin = f(row, "margin")
        low = f(row, "margin_low")
        high = f(row, "margin_high")
        assert low <= margin <= high
        ax.plot([low, high], [yi, yi], color=color, lw=1.65)
        ax.scatter(margin, yi, s=28, color=color, edgecolor="white",
                   linewidth=0.6, zorder=3)
        ax.annotate(fmt3_signed(margin), (margin, yi), xytext=(2, 6),
                    textcoords="offset points", fontsize=FONT["annotation"], color=color)

    ax.set_yticks(y, labels)
    ax.set_xlabel("Preference above 0.500")
    ax.set_xlim(-0.006, 0.0175)
    ax.set_xticks([-0.005, 0, 0.010])
    ax.set_ylim(-0.45, len(rows) - 0.53)
    ax.xaxis.set_major_formatter(FuncFormatter(fmt3))


def draw_panel_c(ax, rows: list[dict[str, str]]) -> None:
    panel_label(ax, "(c)", "KuaiSAR routing")
    labels = [r["setting"] for r in rows]
    scores = [f(r, "score") for r in rows]
    kinds = [r["kind"] for r in rows]
    assert all(s is not None for s in scores)
    y = np.arange(len(rows))[::-1]

    color_map = {
        "upper": COLORS["neutral"],
        "baseline": COLORS["neutral"],
        "gate": COLORS["gate"],
        "control": COLORS["neutral"],
    }
    baseline = next(score for score, kind in zip(scores, kinds) if kind == "baseline")
    ax.axvline(baseline, color=COLORS["neutral"], lw=1.0, linestyle="--")

    for yi, label, score, kind in zip(y, labels, scores, kinds):
        color = color_map[kind]
        ax.scatter([score], [yi], s=44, color=color, edgecolor="white", linewidth=0.7, zorder=3)
        ax.text(0.296, yi, f"{score:.3f}", ha="left", va="center",
                fontsize=FONT["annotation"], color=color)

    ax.set_yticks(y, labels)
    ax.set_xlabel("Reciprocal rank (RR)")
    ax.set_xlim(0.125, 0.322)
    ax.set_xticks([0.14, 0.20, 0.26, 0.30])
    ax.set_ylim(-0.9, len(rows) - 0.38)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}"))


def main() -> None:
    setup_style()
    calibration = read_csv(DATA_DIR / "fig2_calibration.csv")
    specificity = read_csv(DATA_DIR / "fig2_specificity.csv")
    gate = read_csv(DATA_DIR / "fig2_gate.csv")

    fig = plt.figure(figsize=(7, 2.12), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.88, 1.03, 1.46], wspace=0.91)
    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[0, 2]),
    ]

    draw_panel_a(axes[0], calibration)
    draw_panel_b(axes[1], [row for row in specificity if row["regime"] == "KuaiSAR"])
    draw_panel_c(axes[2], gate)

    for ax in axes:
        ax.tick_params(axis="both", length=3, color=COLORS["muted"])
        ax.spines["left"].set_color(COLORS["muted"])
        ax.spines["bottom"].set_color(COLORS["muted"])

    fig.subplots_adjust(left=0.092, right=0.975, top=0.81, bottom=0.21)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG_DIR / f"fig2_main_evidence.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
