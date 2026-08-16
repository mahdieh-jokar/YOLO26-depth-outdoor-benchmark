"""Generate static PNG charts for the README from eval/results/*.csv.

Palette: validated categorical triple (blue/orange/aqua, slots 1-3 of the
reference palette, pre-validated all-pairs in both modes per
dataviz/references/palette.md, so no re-run of the validator is needed for
exactly these three hues) mapped to model size n/m/x. Condition (clean vs
distorted) is encoded via hatching, not a 4th hue, per the "color follows
identity, texture for the accessibility channel" rule.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
FIGDIR = RESULTS / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

# --- palette (light mode, reference instance) ---
SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

MODEL_COLOR = {"n": "#2a78d6", "m": "#eb6834", "x": "#1baf7a"}  # slots 1-3
MODEL_LABEL = {"n": "YOLO26n-depth", "m": "YOLO26m-depth", "x": "YOLO26x-depth"}
COND_HATCH = {"clean": "", "distorted": "////"}
MODEL_ORDER = ["n", "m", "x"]
GPU_LABEL = "NVIDIA GeForce GTX 1650 (4GB)"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK_PRIMARY,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_SECONDARY,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
})


def _clean_axes(ax, hide_x_grid=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    if hide_x_grid:
        ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)


def chart_accuracy_by_model():
    df = pd.read_csv(RESULTS / "headline_accuracy.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    metrics = [("abs_rel", "AbsRel (lower is better)", False),
               ("delta1", "δ1, % of pixels within 1.25x (higher is better)", True)]

    x = np.arange(len(MODEL_ORDER))
    width = 0.32
    for ax, (col, title, as_pct) in zip(axes, metrics):
        for i, cond in enumerate(["clean", "distorted"]):
            vals = [df[(df.model == m) & (df.condition == cond)][col].iloc[0] for m in MODEL_ORDER]
            offs = x + (i - 0.5) * width
            bars = ax.bar(offs, vals, width=width * 0.92,
                           color=[MODEL_COLOR[m] for m in MODEL_ORDER],
                           hatch=COND_HATCH[cond], edgecolor=SURFACE, linewidth=1.2)
            for b, v in zip(bars, vals):
                label = f"{v*100:.0f}%" if as_pct else f"{v:.2f}"
                ax.text(b.get_x() + b.get_width() / 2, v, label, ha="center",
                         va="bottom", fontsize=8.5, color=INK_SECONDARY)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABEL[m].replace("-depth", "") for m in MODEL_ORDER])
        ax.set_title(title, fontsize=11, color=INK_PRIMARY, loc="left")
        if as_pct:
            ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        _clean_axes(ax)

    # legend: hatch = condition (color already reads as model via x-axis)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK_SECONDARY,
                              hatch=COND_HATCH[c], label=c.capitalize()) for c in ["clean", "distorted"]]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.06), fontsize=10)
    fig.suptitle("Accuracy vs. model size (non-occluded pixels, pixel-weighted)",
                 fontsize=12.5, color=INK_PRIMARY, y=1.14, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIGDIR / "01_accuracy_by_model.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def chart_region_breakdown():
    df = pd.read_csv(RESULTS / "region_breakdown.csv")
    regions = ["road", "all_valid", "background", "foreground"]
    region_label = {"road": "Road", "all_valid": "All", "background": "Background", "foreground": "Foreground"}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, cond in zip(axes, ["clean", "distorted"]):
        x = np.arange(len(regions))
        width = 0.26
        for j, m in enumerate(MODEL_ORDER):
            vals = [df[(df.model == m) & (df.condition == cond) & (df.region == r)]["abs_rel"].iloc[0]
                    for r in regions]
            offs = x + (j - 1) * width
            ax.bar(offs, vals, width=width * 0.9, color=MODEL_COLOR[m],
                   label=MODEL_LABEL[m].replace("-depth", ""), edgecolor=SURFACE, linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([region_label[r] for r in regions])
        ax.set_title(cond.capitalize(), fontsize=11, color=INK_PRIMARY, loc="left")
        _clean_axes(ax)
    axes[0].set_ylabel("AbsRel (lower is better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.suptitle("AbsRel by scene region", fontsize=12.5, color=INK_PRIMARY, y=1.16, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIGDIR / "02_region_breakdown.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def chart_speed_accuracy():
    acc = pd.read_csv(RESULTS / "headline_accuracy.csv")
    lat = pd.read_csv(RESULTS / "latency.csv")
    df = acc.merge(lat, on=["model", "condition"])

    fig, ax = plt.subplots(figsize=(6.4, 5))
    marker = {"clean": "o", "distorted": "^"}
    for _, row in df.iterrows():
        ax.scatter(row["median_ms"], row["delta1"], s=170,
                   color=MODEL_COLOR[row["model"]], marker=marker[row["condition"]],
                   edgecolor=SURFACE, linewidth=1.2, zorder=3)
    for m in MODEL_ORDER:
        r = df[(df.model == m) & (df.condition == "clean")].iloc[0]
        ax.annotate(MODEL_LABEL[m].replace("-depth", ""), (r["median_ms"], r["delta1"]),
                    xytext=(8, 6), textcoords="offset points", fontsize=9.5, color=INK_SECONDARY)

    ax.set_xlabel(f"Median latency (ms/frame, {GPU_LABEL})")
    ax.set_ylabel("δ1 (higher is better)")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_title("Speed vs. accuracy tradeoff", fontsize=12.5, color=INK_PRIMARY, loc="left")
    _clean_axes(ax, hide_x_grid=False)

    handles = [plt.Line2D([0], [0], marker=marker[c], color="w", markerfacecolor=INK_MUTED,
                           markersize=9, label=c.capitalize()) for c in ["clean", "distorted"]]
    ax.legend(handles=handles, frameon=False, loc="lower right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIGDIR / "03_speed_accuracy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def chart_foreground_flip():
    df = pd.read_csv(RESULTS / "frame_metrics.csv")
    sub = df[(df.model == "x") & (df.condition == "clean") & (df.region == "foreground")]
    sub = sub[sub.frame < 26].sort_values("frame")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axhspan(0, 1, color=GRID, alpha=0.5, zorder=0)
    ax.plot(sub.frame, sub.delta1, color=MODEL_COLOR["x"], linewidth=2, marker="o",
            markersize=5, zorder=3)
    ax.axhline(1.0, color=BASELINE, linewidth=1)
    ax.set_ylim(-0.05, 1.05)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlabel("Frame index")
    ax.set_ylabel("δ1 on foreground pixels")
    ax.set_title("YOLO26x-depth: the near-object bias stays put, but δ1 flips pass/fail frame to frame",
                 fontsize=11.5, color=INK_PRIMARY, loc="left")
    _clean_axes(ax, hide_x_grid=False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "04_foreground_boundary_flip.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    chart_accuracy_by_model()
    chart_region_breakdown()
    # chart_speed_accuracy() intentionally not called: dropped from the
    # README while the speed/accuracy numbers get a closer look. The
    # function is still here, re-enable once that's resolved.
    chart_foreground_flip()
    print("wrote charts to", FIGDIR)
