# Dataset

This benchmark uses the **van der Mark / TNO synthetic stereo driving dataset**
(created with the MARS/PRESCAN vehicle sensor simulator, Wannes van der Mark,
TNO, 2005): 326 frames of a virtual drive through a city-like environment,
with pixel-exact stereo disparity ground truth, semantic pixel-class masks,
and a distorted/noisy twin of the same 326 scenes.

**It is not included in this repository.** The original readme restricts
"running, compilation and modification of this source code / data ... to
evaluation, education and research purposes," so it isn't redistributed
here. Get it from the original source:

> https://www.cs.auckland.ac.nz/~wvan185/StereoVisionMarsPrescan

## Expected layout

Once downloaded, place it at `refrence/` (matching `.gitignore`) with this
structure:

```
refrence/
├── OrigImages0tm325/
│   ├── Left/left0000.tif ... left0325.tif   # clean RGB, 512x512
│   └── Right/
├── DistortedStereoImages/
│   ├── Left/left0000.pgm ... left0325.pgm   # + sensor noise/vignetting/calib error, grayscale
│   └── Right/
└── GroundTruth/
    ├── Disparity/
    │   ├── Disparities/disparity0000.bin ... disparity0325.bin   # parsed directly by this repo
    │   └── readme.txt                                             # format spec + the author's own reference loader
    └── PixelClasses/
        ├── Road/, Sky/, NonOcclusions/    # all 326 frames
        └── Foreground/, Background/       # frames 0000-0099 only
```

This is the layout as distributed by the original source. There is no
pre-decoded text/CSV form of the disparities in the official download; this
repo parses the `.bin` files directly (see below).

## Camera model

From the dataset's own readme files:

| Parameter | Value |
|---|---|
| Pixel size | 1.0e-5 m/px |
| Focal length | 6.18e-3 m → **618.0 px** |
| Baseline | 0.25 m |
| Resolution | 512×512 |

Disparity → metric depth: **`depth[m] = (618.0 × 0.25) / disparity[px]`**
(see `eval/gt_loader.py`).

## Scene distance range

Computed from the ground-truth depth itself, across all 326 frames
(non-occluded, valid pixels only):

| | Value |
|---|---|
| Range | 3.56 m – 150.4 m |
| Median | 9.0 m |
| 95th percentile | 40.0 m |
| 99th percentile | 65.7 m |

This is an **outdoor but near-field-dominant** scene, a city street, not a
highway or open landscape: half of all scored pixels are under 9 m, and it
only occasionally reaches out past 100 m (far building facades). Keep that in
mind when reading the results, they say more about near-to-mid-range outdoor
accuracy than long-range.

## `.bin` disparity format

3× `uint16` header (width, height, disparity-scale=1000), then
`width×height` `uint16` values (divide by scale for pixel disparity), as
documented in `GroundTruth/Disparity/readme.txt`, which also ships the
author's own reference loader source. `eval/gt_loader.py` parses the format
directly rather than depending on that loader; the one detail worth calling
out is that the reference Matlab loader does `reshape(v, h, w)'`
(column-major then transpose), which, since `w == h == 512` here, is
algebraically identical to the plain row-major reshape to `(w, h)` that
`gt_loader.py` does.
