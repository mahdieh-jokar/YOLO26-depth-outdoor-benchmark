"""Aggregate eval/results/frame_metrics.csv into the headline Phase 1 tables:
  1) accuracy vs model size (n/m/x), clean images, region=non_occluded
  2) robustness: clean vs distorted, per model
  3) region breakdown (road/foreground/background) per model x condition
  4) latency (median ms/frame, excluding first-frame CUDA warmup outlier)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"


def weighted_mean(df: pd.DataFrame, col: str) -> float:
    """Pixel-count-weighted mean across frames (n = valid px per frame)."""
    w = df["n"].to_numpy(dtype=np.float64)
    v = df[col].to_numpy(dtype=np.float64)
    ok = ~np.isnan(v) & (w > 0)
    if not ok.any():
        return float("nan")
    return float(np.average(v[ok], weights=w[ok]))


def summarize(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    metrics = ["abs_rel", "rmse", "delta1", "delta2", "delta3", "silog"]
    rows = []
    for keys, g in df.groupby(group_cols):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, keys))
        for m in metrics:
            row[m] = weighted_mean(g, m)
        row["n_frames"] = g["frame"].nunique()
        row["n_px_total"] = int(g["n"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(RESULTS / "frame_metrics.csv")
    model_order = pd.CategoricalDtype(["n", "m", "x"], ordered=True)
    df["model"] = df["model"].astype(model_order)

    # --- 1+2) accuracy vs model size, clean vs distorted, fair (non_occluded) region ---
    fair = df[df["region"] == "non_occluded"]
    headline = summarize(fair, ["model", "condition"]).sort_values(["model", "condition"])
    headline.to_csv(RESULTS / "headline_accuracy.csv", index=False)

    # --- 3) region breakdown ---
    region_tbl = summarize(df[df["region"] != "sky"], ["model", "condition", "region"])
    region_tbl = region_tbl.sort_values(["region", "model", "condition"])
    region_tbl.to_csv(RESULTS / "region_breakdown.csv", index=False)

    # --- 4) latency: exclude frame 0 (CUDA warmup) per model/condition, use median ---
    lat = df[df["frame"] > 0].drop_duplicates(["model", "condition", "frame"])
    lat_tbl = lat.groupby(["model", "condition"], observed=True)["latency_ms"].agg(
        median_ms="median", p95_ms=lambda s: s.quantile(0.95), mean_ms="mean"
    ).reset_index()
    lat_tbl.to_csv(RESULTS / "latency.csv", index=False)

    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")

    print("\n=== Headline accuracy (non_occluded region, pixel-weighted) ===")
    print(headline.to_string(index=False))

    print("\n=== Region breakdown ===")
    print(region_tbl.to_string(index=False))

    print("\n=== Latency (ms/frame, median, frame0 warmup excluded) ===")
    print(lat_tbl.to_string(index=False))


if __name__ == "__main__":
    main()
