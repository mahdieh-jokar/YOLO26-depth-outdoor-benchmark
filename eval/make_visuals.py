"""Qualitative outputs: RGB/GT/prediction comparison panels, a per-model
error-heatmap panel, and a driving-sequence demo video (MP4) + GIF for the
README.

Depth uses 'viridis' (perceptually uniform, CVD-safe, the domain-standard
colormap for depth maps) rather than the abstract chart palette, since this
is imagery, not an analytical chart. Error maps use 'Reds' (single-hue
sequential) to keep "depth" and "error" visually distinct semantic channels.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ultralytics import YOLO

from gt_loader import DatasetGT

ROOT = Path(__file__).resolve().parent
DS = DatasetGT(root=ROOT.parent / "refrence")
QUAL_DIR = ROOT / "results" / "qualitative"
MEDIA_DIR = ROOT / "results" / "media"
QUAL_DIR.mkdir(parents=True, exist_ok=True)
MEDIA_DIR.mkdir(parents=True, exist_ok=True)

VMAX_M = 50.0  # shared depth color scale (meters) across all panels
CMAP = plt.get_cmap("viridis")
INVALID_RGB = (40, 40, 40)  # dark gray for "no ground truth" pixels


def colorize_depth(depth: np.ndarray, vmax: float = VMAX_M, invalid_mask: np.ndarray | None = None) -> np.ndarray:
    norm = np.clip(depth / vmax, 0, 1)
    rgb = (CMAP(norm)[..., :3] * 255).astype(np.uint8)
    if invalid_mask is not None:
        rgb[invalid_mask] = INVALID_RGB
    return rgb


def predict(model: YOLO, bgr: np.ndarray) -> np.ndarray:
    res = model.predict(source=bgr, imgsz=512, verbose=False)[0]
    d = res.depth.data.squeeze().detach().cpu().numpy().astype(np.float32)
    if d.shape != (512, 512):
        d = cv2.resize(d, (512, 512), interpolation=cv2.INTER_LINEAR)
    return d


def comparison_panel(frame_idx: int, models: dict[str, YOLO], out_name: str, condition: str = "clean"):
    gt = DS.frame(frame_idx)
    path = DS.orig_left_path(frame_idx) if condition == "clean" else DS.distorted_left_path(frame_idx)
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    invalid = np.isnan(gt.depth)
    gt_vis = colorize_depth(np.nan_to_num(gt.depth), invalid_mask=invalid)

    cols = [("Input", rgb), ("Ground truth", gt_vis)]
    for name, model in models.items():
        pred = predict(model, bgr)
        cols.append((f"YOLO26{name}-depth", colorize_depth(pred)))

    fig, axes = plt.subplots(1, len(cols), figsize=(3.1 * len(cols), 3.15))
    for ax, (title, img) in zip(axes, cols):
        ax.imshow(img)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.subplots_adjust(top=0.86, wspace=0.05)
    fig.suptitle(f"Frame {frame_idx:04d} ({condition})", fontsize=12, y=0.98)

    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, VMAX_M))
    cbar = fig.colorbar(sm, ax=axes, shrink=0.75, pad=0.015, label="depth (m)")

    fig.savefig(QUAL_DIR / out_name, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_name)


def error_heatmap_multi(frame_idx: int, models: dict[str, YOLO], out_name: str):
    """Input | per-model abs-rel error, same frame, same color scale, so the
    three models' failure patterns can be compared directly (which region
    each one struggles with) instead of just their aggregate numbers."""
    gt = DS.frame(frame_idx)
    bgr = cv2.imread(str(DS.orig_left_path(frame_idx)), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    valid = gt.valid_mask(require_non_occ=True)

    cols = [("Input", rgb)]
    for name, model in models.items():
        pred = predict(model, bgr)
        err = np.zeros_like(gt.depth)
        err[valid] = np.abs(pred[valid] - gt.depth[valid]) / gt.depth[valid]
        err_vis = (plt.get_cmap("Reds")(np.clip(err, 0, 1))[..., :3] * 255).astype(np.uint8)
        err_vis[~valid] = INVALID_RGB
        cols.append((f"YOLO26{name}-depth error", err_vis))

    fig, axes = plt.subplots(1, len(cols), figsize=(3.1 * len(cols), 3.15))
    for ax, (title, img) in zip(axes, cols):
        ax.imshow(img)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.subplots_adjust(top=0.86, wspace=0.05)
    fig.suptitle(f"Frame {frame_idx:04d}: per-model error (red = worse, dark gray = no ground truth)",
                 fontsize=12, y=0.98)

    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap("Reds"), norm=plt.Normalize(0, 1))
    fig.colorbar(sm, ax=axes, shrink=0.75, pad=0.015, label="abs-rel error")

    fig.savefig(QUAL_DIR / out_name, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_name)


def _label_font(size: int):
    from PIL import ImageFont

    for candidate in ("arialbd.ttf", "arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _labeled_header(width: int, labels: list[str], margin_h: int = 56) -> np.ndarray:
    """A white strip with one label centered over each equal-width panel, so
    a multi-panel comparison is self-explanatory even outside the README
    (e.g. downloaded standalone, or on LinkedIn). Sized generously (real
    truetype font, tall margin) because this still needs to read after the
    GIF export downscales the whole frame."""
    from PIL import ImageDraw

    header = Image.new("RGB", (width, margin_h), (255, 255, 255))
    draw = ImageDraw.Draw(header)
    font = _label_font(size=int(margin_h * 0.42))
    n = len(labels)
    section = width // n
    for i, label in enumerate(labels):
        cx = i * section + section // 2
        draw.text((cx, margin_h // 2), label, fill=(15, 15, 15), anchor="mm", font=font)
        if i > 0:
            x = i * section
            draw.line([(x, 6), (x, margin_h - 6)], fill=(190, 190, 190), width=2)
    return np.array(header)


def _watermark_footer(width: int, height: int = 80) -> np.ndarray | None:
    """A white footer strip with a small personal watermark (me.jpg) centered
    in it, for the demo video/GIF. Sized modestly against the frame width
    (a fixed-height row, not a full-width banner) so it reads as a small
    credit line, not a distraction.

    me.jpg is a personal photo and is intentionally NOT committed to this
    repo (see .gitignore); it's composited into the rendered video/GIF
    locally, and only those rendered files are published. If it isn't
    present (e.g. on a fresh clone), this returns None and the caller skips
    the footer entirely rather than erroring."""
    photo_path = ROOT.parent / "me.jpg"
    if not photo_path.exists():
        print("me.jpg not found next to the repo root, skipping watermark footer")
        return None
    photo = Image.open(photo_path).convert("RGB")
    scale = height / photo.height
    photo = photo.resize((max(1, int(photo.width * scale)), height), Image.LANCZOS)
    footer = Image.new("RGB", (width, height), (255, 255, 255))
    x = (width - photo.width) // 2
    footer.paste(photo, (x, 0))
    return np.array(footer)


def make_demo_video(model: YOLO, model_name: str, frame_range=range(0, 200), fps=15,
                     mp4_name="depth_demo.mp4", gif_name="depth_demo.gif",
                     gif_stride=3, gif_max_frames=60, gif_width=1000):
    frames_bgr = []
    for i, idx in enumerate(frame_range):
        gt = DS.frame(idx)
        bgr = cv2.imread(str(DS.orig_left_path(idx)), cv2.IMREAD_COLOR)

        pred = predict(model, bgr)
        pred_rgb = colorize_depth(pred)
        pred_bgr = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR)

        invalid = np.isnan(gt.depth)
        gt_rgb = colorize_depth(np.nan_to_num(gt.depth), invalid_mask=invalid)
        gt_bgr = cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2BGR)

        row = np.hstack([bgr, gt_bgr, pred_bgr])
        frames_bgr.append(row)

    h, w = frames_bgr[0].shape[:2]
    header_rgb = _labeled_header(w, ["Input", "Ground truth", f"{model_name} prediction"])
    header_bgr = cv2.cvtColor(header_rgb, cv2.COLOR_RGB2BGR)
    frames_bgr = [np.vstack([header_bgr, f]) for f in frames_bgr]

    h, w = frames_bgr[0].shape[:2]
    footer_rgb = _watermark_footer(w)
    footer_h = 0
    if footer_rgb is not None:
        footer_h = footer_rgb.shape[0]
        footer_bgr = cv2.cvtColor(footer_rgb, cv2.COLOR_RGB2BGR)
        frames_bgr = [np.vstack([f, footer_bgr]) for f in frames_bgr]

    h, w = frames_bgr[0].shape[:2]
    mp4_path = MEDIA_DIR / mp4_name
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames_bgr:
        writer.write(f)
    writer.release()
    print("wrote", mp4_path, f"({len(frames_bgr)} frames @ {fps}fps)")

    gif_frames = []
    scale = gif_width / w
    for f in frames_bgr[::gif_stride][:gif_max_frames]:
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        # INTER_AREA gives a noticeably cleaner downscale than the default
        # linear interpolation, this is a large shrink (1536px source down
        # to gif_width), not an enlargement.
        rgb = cv2.resize(rgb, (gif_width, int(round(rgb.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        gif_frames.append(Image.fromarray(rgb))
    footer_h_scaled = int(round(footer_h * scale)) if footer_h else 0

    # Shared palette across all frames, sampled from the first/middle/last
    # frame (not just frame 0) so it covers the full range of colors that
    # appear over the sequence, quantized once and reused instead of each
    # frame picking its own palette independently (that's what was causing
    # blotchy, flickery banding on the depth colormap).
    sample_idxs = sorted({0, len(gif_frames) // 2, len(gif_frames) - 1})
    sample = Image.new("RGB", (gif_frames[0].width, gif_frames[0].height * len(sample_idxs)))
    for i, idx in enumerate(sample_idxs):
        sample.paste(gif_frames[idx], (0, i * gif_frames[0].height))
    palette_img = sample.quantize(colors=256, method=Image.MEDIANCUT)

    quantized = []
    for f in gif_frames:
        q = f.quantize(palette=palette_img, dither=Image.FLOYDSTEINBERG)
        if footer_h_scaled > 0:
            # Dithering is what was making the watermark photo look grainy/
            # degraded: it's meant to hide banding in smooth colormap
            # gradients, but on a small photo it just adds noise. Re-quantize
            # just that strip against the same palette without dithering
            # (flat nearest-color mapping reads cleaner for a photo at this
            # size) and patch it back in.
            y0 = f.height - footer_h_scaled
            footer_clean = f.crop((0, y0, f.width, f.height)).quantize(palette=palette_img, dither=Image.NONE)
            q.paste(footer_clean, (0, y0))
        quantized.append(q)
    gif_frames = quantized

    gif_path = MEDIA_DIR / gif_name
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:],
                        duration=1000 // 8, loop=0, optimize=False)
    print("wrote", gif_path, f"({len(gif_frames)} frames, {gif_width}px wide)")


DEMO_FRAME = 89  # closest-to-median AbsRel across n/m/x on clean/all_valid,
# has road, foreground vehicle, background buildings, and sky all in one
# scene, and sits well outside both the frame-0 CUDA-warmup window and the
# 10-25 range where the foreground δ1 swing (see chart 04) happens, so it's
# a "typical" frame rather than a cherry-picked or edge-case one.

if __name__ == "__main__":
    models = {size: YOLO(str(ROOT / "weights" / f"yolo26{size}-depth.pt")) for size in ["n", "m", "x"]}

    comparison_panel(DEMO_FRAME, models, f"panel_frame{DEMO_FRAME:04d}_clean.png", "clean")
    comparison_panel(DEMO_FRAME, models, f"panel_frame{DEMO_FRAME:04d}_distorted.png", "distorted")
    error_heatmap_multi(DEMO_FRAME, models, f"error_frame{DEMO_FRAME:04d}_all_models.png")

    import sys
    if "--skip-video" not in sys.argv:
        make_demo_video(models["x"], "YOLO26x-depth", frame_range=range(0, 200), fps=15)
