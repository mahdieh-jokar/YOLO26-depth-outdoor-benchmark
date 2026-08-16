"""
Phase 1 evaluation: run YOLO26n/m/x-depth on the van der Mark synthetic
driving dataset (clean TIFFs + distorted/noisy PGMs, same 326 scenes,
same ground truth) and score against metric-scale disparity-derived depth.

Usage:
    python run_eval.py --frames 5          # quick smoke test
    python run_eval.py                     # full 326-frame run
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from gt_loader import DatasetGT
from metrics import compute_metrics

MODELS = {
    "n": "weights/yolo26n-depth.pt",
    "m": "weights/yolo26m-depth.pt",
    "x": "weights/yolo26x-depth.pt",
}
IMGSZ = 512  # matches GT resolution exactly, avoids resampling error


def predict_depth(model: YOLO, img_path: Path) -> tuple[np.ndarray, float]:
    # Load via cv2 (not ultralytics' path loader) since it doesn't recognize
    # .pgm; cv2.IMREAD_COLOR also transparently replicates grayscale PGM to
    # 3 channels, so clean (.tif) and distorted (.pgm) frames go through the
    # same code path.
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(img_path)
    t0 = time.perf_counter()
    res = model.predict(source=img, imgsz=IMGSZ, verbose=False)[0]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    depth = res.depth.data.squeeze().detach().cpu().numpy().astype(np.float32)
    if depth.shape != (512, 512):
        depth = cv2.resize(depth, (512, 512), interpolation=cv2.INTER_LINEAR)
    return depth, dt_ms


def score_frame(pred: np.ndarray, gt, region_masks: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for region, mask in region_masks.items():
        rows.append({"region": region, **compute_metrics(pred, gt.depth, mask)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=None, help="limit number of frames (smoke test)")
    ap.add_argument("--models", nargs="+", default=list(MODELS.keys()))
    ap.add_argument("--out", default="results/frame_metrics.csv")
    args = ap.parse_args()

    ds = DatasetGT(root=Path(__file__).resolve().parent.parent / "refrence")
    n_frames = args.frames or len(ds)
    out_path = Path(__file__).resolve().parent / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for size in args.models:
        weight_path = Path(__file__).resolve().parent / MODELS[size]
        print(f"=== loading yolo26{size}-depth ===")
        model = YOLO(str(weight_path))

        for condition, path_fn in [
            ("clean", ds.orig_left_path),
            ("distorted", ds.distorted_left_path),
        ]:
            print(f"--- {size} / {condition} ---")
            for idx in range(n_frames):
                gt = ds.frame(idx)
                valid = gt.valid_mask(require_non_occ=False)
                non_occ = gt.valid_mask(require_non_occ=True)

                region_masks = {
                    "all_valid": valid,
                    "non_occluded": non_occ,
                    "road": valid & gt.road,
                    "sky": valid & gt.sky,
                }
                if gt.foreground is not None:
                    region_masks["foreground"] = valid & gt.foreground
                if gt.background is not None:
                    region_masks["background"] = valid & gt.background

                img_path = path_fn(idx)
                pred, dt_ms = predict_depth(model, img_path)

                for row in score_frame(pred, gt, region_masks):
                    row.update(model=size, condition=condition, frame=idx, latency_ms=dt_ms)
                    all_rows.append(row)

                if idx % 50 == 0:
                    print(f"  frame {idx}/{n_frames} ({dt_ms:.1f} ms)")

        del model

    df = pd.DataFrame(all_rows)
    df.to_csv(out_path, index=False)
    print(f"\nwrote {len(df)} rows -> {out_path}")


if __name__ == "__main__":
    main()
