"""Depth-estimation error metrics, matching the definitions Ultralytics
reports for YOLO26-depth (delta1-3, AbsRel, RMSE, SILog) so our numbers are
directly comparable to their published figures."""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def compute_metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict:
    """pred, gt: (H,W) metric depth in meters. mask: bool (H,W), pixels to score."""
    n = int(mask.sum())
    if n == 0:
        return dict(abs_rel=np.nan, rmse=np.nan, delta1=np.nan, delta2=np.nan,
                     delta3=np.nan, silog=np.nan, n=0)

    p = np.clip(pred[mask].astype(np.float64), EPS, None)
    g = np.clip(gt[mask].astype(np.float64), EPS, None)

    abs_rel = float(np.mean(np.abs(p - g) / g))
    rmse = float(np.sqrt(np.mean((p - g) ** 2)))

    ratio = np.maximum(p / g, g / p)
    delta1 = float(np.mean(ratio < 1.25))
    delta2 = float(np.mean(ratio < 1.25 ** 2))
    delta3 = float(np.mean(ratio < 1.25 ** 3))

    log_diff = np.log(p) - np.log(g)
    silog = float(np.sqrt(np.mean(log_diff ** 2) - np.mean(log_diff) ** 2) * 100)

    return dict(abs_rel=abs_rel, rmse=rmse, delta1=delta1, delta2=delta2,
                 delta3=delta3, silog=silog, n=n)
