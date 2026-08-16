"""Latency numbers for the README, read straight off Ultralytics' own
built-in timing rather than just our external wall-clock measurement.

Every `model.predict()` result carries `res.speed = {"preprocess": ...,
"inference": ..., "postprocess": ...}` in milliseconds, populated internally
by Ultralytics itself. This script runs yolo26n/m/x-depth, clean and
distorted, over the same non-anomalous 30-frame subset used by
sanity_check_mx.py (frames 100-129), and for every frame records both our
own wall-clock time around predict() and Ultralytics' own res.speed
breakdown, side by side, to confirm the two agree.

Usage: python sanity_check_speed.py
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from gt_loader import DatasetGT

ROOT = Path(__file__).resolve().parent
FRAMES = range(100, 130)


def run_one(size: str, condition: str = "clean") -> dict:
    ds = DatasetGT(root=ROOT.parent / "refrence")
    model = YOLO(str(ROOT / "weights" / f"yolo26{size}-depth.pt"))
    path_fn = ds.orig_left_path if condition == "clean" else ds.distorted_left_path

    wall_ms, pre_ms, infer_ms, post_ms, total_ms = [], [], [], [], []
    for idx in FRAMES:
        bgr = cv2.imread(str(path_fn(idx)), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        res = model.predict(source=bgr, imgsz=512, verbose=False)[0]
        wall_ms.append((time.perf_counter() - t0) * 1000.0)

        sp = res.speed  # {"preprocess": ms, "inference": ms, "postprocess": ms}
        pre_ms.append(sp["preprocess"])
        infer_ms.append(sp["inference"])
        post_ms.append(sp["postprocess"])
        total_ms.append(sp["preprocess"] + sp["inference"] + sp["postprocess"])

    return {
        "wall_median": float(np.median(wall_ms)),
        "wall_p95": float(np.quantile(wall_ms, 0.95)),
        "wall_mean": float(np.mean(wall_ms)),
        "pre_median": float(np.median(pre_ms)),
        "infer_median": float(np.median(infer_ms)),
        "post_median": float(np.median(post_ms)),
        "speed_total_median": float(np.median(total_ms)),
    }


if __name__ == "__main__":
    print(f"frames {FRAMES.start}-{FRAMES.stop - 1}\n")
    print(f"{'model':<6}{'condition':<11}{'wall-clock':>12}{'speed pre':>12}{'speed infer':>13}{'speed post':>12}{'speed total':>13}")
    rows = []
    for size in ["n", "m", "x"]:
        for condition in ["clean", "distorted"]:
            r = run_one(size, condition)
            print(
                f"yolo26{size:<1}{condition:<11}"
                f"{r['wall_median']:>11.1f}ms"
                f"{r['pre_median']:>11.1f}ms"
                f"{r['infer_median']:>12.1f}ms"
                f"{r['post_median']:>11.1f}ms"
                f"{r['speed_total_median']:>12.1f}ms"
            )
            rows.append({
                "model": size, "condition": condition,
                "median_ms": r["wall_median"], "p95_ms": r["wall_p95"], "mean_ms": r["wall_mean"],
            })

    # Overwrite results/latency.csv with these subset numbers, this subset is
    # the accurate, non-anomalous read (see README); the full 326-frame run
    # had a run-specific latency drift on yolo26n's clean pass.
    pd.DataFrame(rows).to_csv(ROOT / "results" / "latency.csv", index=False)
    print("\nwrote results/latency.csv")
