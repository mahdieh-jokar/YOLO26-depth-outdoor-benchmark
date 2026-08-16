"""
Ground-truth loader for the van der Mark / TNO PRESCAN synthetic stereo
driving dataset (refrence/).

Camera intrinsics (from refrence/OrigImages0tm325/readme.txt):
    pixel size    = 1.0e-5 m/px
    focal length  = 6.18e-3 m  -> 618.0 px
    baseline      = 0.25 m

Disparity -> metric depth:  depth[m] = (FOCAL_PX * BASELINE_M) / disparity[px]

We read the raw `GroundTruth/Disparity/Disparities/disparityNNNN.bin` files
directly, per the format documented in the dataset's own
`GroundTruth/Disparity/readme.txt` (mirrored in its `Matlab/` and `C_Loader/`
reference code). Cross-checked: the sentinel disparity value 0.077 (scaled:
77) corresponds 1:1 with the Sky mask (100% of Sky pixels carry it) and
marks "no valid depth" (simulator far-clip / sky), so we treat any disparity
<= DISP_MIN as invalid rather than a real 2000m+ depth.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

FOCAL_PX = 6.180e-3 / 1.0e-5  # 618.0 px
BASELINE_M = 0.25
DISP_SCALE = 1000.0

# Below this disparity (px) treat depth as invalid (sky / simulator far-clip
# sentinel, observed at disparity==0.077px in every frame). Anything above
# this and below MAX_DEPTH_M is a real, trustworthy metric depth.
DISP_MIN = 0.5
MAX_DEPTH_M = 500.0


def load_disparity_bin(path: Path) -> np.ndarray:
    """Raw .bin disparity file -> (W, H) float32 disparity in pixels.

    Format (readme.txt, mirrored by the dataset's own Matlab loader): 3x
    uint16 header (width, height, scale=1000), then width*height uint16
    values. Matlab does `reshape(v, h, w)'` (column-major then transpose);
    since w == h == 512 here that is algebraically identical to a plain
    row-major reshape to (w, h), which is what we do below. Every .bin file
    in the dataset has the expected exact byte count for its header-declared
    width/height (checked below, raises if not).
    """
    with open(path, "rb") as f:
        header = np.frombuffer(f.read(6), dtype="<u2")
        w, h, factor = int(header[0]), int(header[1]), int(header[2])
        data = np.frombuffer(f.read(), dtype="<u2")
    if data.size != w * h:
        raise ValueError(f"{path}: expected {w*h} values, got {data.size}")
    return data.reshape(w, h).astype(np.float32) / factor


def disparity_to_depth(disp: np.ndarray) -> np.ndarray:
    """Disparity (px) -> metric depth (m); invalid pixels are NaN."""
    depth = np.full(disp.shape, np.nan, dtype=np.float32)
    valid = disp > DISP_MIN
    depth[valid] = (FOCAL_PX * BASELINE_M) / disp[valid]
    depth[depth > MAX_DEPTH_M] = np.nan
    return depth


def load_mask(path: Path) -> np.ndarray:
    """PGM binary mask -> bool array, True where pixel intensity == 255."""
    return np.array(Image.open(path)) > 127


@dataclass
class FrameGT:
    idx: int
    depth: np.ndarray          # (512,512) float32, NaN where invalid
    disp: np.ndarray           # (512,512) float32 px
    road: np.ndarray           # bool mask
    sky: np.ndarray            # bool mask
    non_occ: np.ndarray        # bool mask, True == non-occluded (reliable) pixel
    foreground: np.ndarray | None  # bool mask, only frames 0-99
    background: np.ndarray | None  # bool mask, only frames 0-99

    def valid_mask(self, require_non_occ: bool = True) -> np.ndarray:
        """Pixels with a real metric-depth value (optionally also non-occluded)."""
        m = ~np.isnan(self.depth)
        if require_non_occ:
            m &= self.non_occ
        return m


class DatasetGT:
    """Ground-truth accessor for refrence/. Frame indices 0..325."""

    N_FRAMES = 326
    N_FOREGROUND_BACKGROUND = 100  # only frames 0000..0099 have fg/bg masks

    def __init__(self, root: str | Path = "refrence"):
        self.root = Path(root)
        self.gt_bin_dir = self.root / "GroundTruth" / "Disparity" / "Disparities"
        self.pc_dir = self.root / "GroundTruth" / "PixelClasses"
        self.orig_left_dir = self.root / "OrigImages0tm325" / "Left"
        self.distorted_left_dir = self.root / "DistortedStereoImages" / "Left"

    def frame(self, idx: int) -> FrameGT:
        s = f"{idx:04d}"
        disp = load_disparity_bin(self.gt_bin_dir / f"disparity{s}.bin")
        depth = disparity_to_depth(disp)

        road = load_mask(self.pc_dir / "Road" / f"road{s}.pgm")
        sky = load_mask(self.pc_dir / "Sky" / f"sky{s}.pgm")
        non_occ = load_mask(self.pc_dir / "NonOcclusions" / f"Occlusions{s}.pgm")

        fg = bg = None
        if idx < self.N_FOREGROUND_BACKGROUND:
            fg_path = self.pc_dir / "Foreground" / f"foreground{s}.pgm"
            bg_path = self.pc_dir / "Background" / f"background{s}.pgm"
            if fg_path.exists():
                fg = load_mask(fg_path)
            if bg_path.exists():
                bg = load_mask(bg_path)

        return FrameGT(idx, depth, disp, road, sky, non_occ, fg, bg)

    def orig_left_path(self, idx: int) -> Path:
        return self.orig_left_dir / f"left{idx:04d}.tif"

    def distorted_left_path(self, idx: int) -> Path:
        return self.distorted_left_dir / f"left{idx:04d}.pgm"

    def __len__(self) -> int:
        return self.N_FRAMES


if __name__ == "__main__":
    ds = DatasetGT()
    g = ds.frame(0)
    valid = g.valid_mask(require_non_occ=False)
    valid_no = g.valid_mask(require_non_occ=True)
    print(f"frame 0: depth valid px = {valid.mean():.3f}, "
          f"non-occ valid px = {valid_no.mean():.3f}")
    print(f"depth range (valid): {g.depth[valid].min():.2f}m - {g.depth[valid].max():.2f}m, "
          f"median {np.nanmedian(g.depth[valid]):.2f}m")
    print(f"road px = {g.road.mean():.3f}, sky px = {g.sky.mean():.3f}")
    print("orig left exists:", ds.orig_left_path(0).exists())
    print("distorted left exists:", ds.distorted_left_path(0).exists())
