"""Independent re-check of the m-vs-x result, written from scratch rather
than reusing run_eval.py's loop or model-caching pattern, to rule out any
subtle state leak in the main eval as the explanation for why yolo26x-depth
doesn't clearly beat yolo26m-depth here.

Frame range: 100-129 (30 frames), deliberately avoiding frame 0 (CUDA
warmup skews its latency, and it's the very first frame of the sequence)
and the 0-25 window where the foreground δ1 swing happens, so this is a
plain, unremarkable slice of the dataset, not a region already known to be
unusual.

Usage: python sanity_check_mx.py
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from gt_loader import DatasetGT
from metrics import compute_metrics

ROOT = Path(__file__).resolve().parent
FRAMES = range(100, 130)


def run_one(size: str) -> dict:
    ds = DatasetGT(root=ROOT.parent / "refrence")
    model = YOLO(str(ROOT / "weights" / f"yolo26{size}-depth.pt"))

    all_rel = []
    all_delta1 = []
    n_px = 0
    for idx in FRAMES:
        gt = ds.frame(idx)
        mask = gt.valid_mask(require_non_occ=True)
        bgr = cv2.imread(str(ds.orig_left_path(idx)), cv2.IMREAD_COLOR)
        res = model.predict(source=bgr, imgsz=512, verbose=False)[0]
        pred = res.depth.data.squeeze().detach().cpu().numpy().astype(np.float32)
        if pred.shape != (512, 512):
            pred = cv2.resize(pred, (512, 512), interpolation=cv2.INTER_LINEAR)

        m = compute_metrics(pred, gt.depth, mask)
        all_rel.append(m["abs_rel"] * m["n"])
        all_delta1.append(m["delta1"] * m["n"])
        n_px += m["n"]

    return {"abs_rel": sum(all_rel) / n_px, "delta1": sum(all_delta1) / n_px, "n_px": n_px}


if __name__ == "__main__":
    print(f"frames {FRAMES.start}-{FRAMES.stop - 1}, clean, non_occluded pixels\n")
    results = {}
    for size in ["m", "x"]:
        r = run_one(size)
        results[size] = r
        print(f"yolo26{size}-depth: abs_rel={r['abs_rel']:.4f}  delta1={r['delta1']:.4f}  (n_px={r['n_px']})")

    print("\nfor comparison, the full 326-frame clean/non_occluded numbers from headline_accuracy.csv were:")
    print("  m: abs_rel=0.1913  delta1=0.6471")
    print("  x: abs_rel=0.1941  delta1=0.6499")
