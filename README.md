# YOLO26-Depth on a Synthetic Driving Benchmark

Ultralytics added **monocular depth estimation** to YOLO26: estimating
real-world distance from a single camera, no calibration step, straight to a
metric-scale depth map. They benchmarked it indoors, on NYU Depth V2, and
published no outdoor numbers. I had a synthetic driving dataset with
pixel-exact ground truth sitting around, so I pointed all three model sizes
(`n`/`m`/`x`) at it and checked what holds up outdoors and what doesn't,
including chasing down a couple of results that looked wrong until I could
confirm they weren't.

![demo](eval/results/media/depth_demo.gif)

## TL;DR

- Tested `yolo26n/m/x-depth` on 326 frames of a synthetic driving sequence
  with pixel-exact metric ground truth, in both clean and sensor-noise/
  vignetting-distorted conditions.
- **δ1 lands at 0.59 to 0.65 here**, well under Ultralytics' reported 0.88 to
  0.93 on NYU. That's an expected domain gap for an outdoor/automotive scene,
  but it's the number that was missing.
- **Bigger model isn't a clean win.** `m` and `x` both beat `n` on AbsRel, but
  which of `m` or `x` wins depends on which part of the sequence you look at
  (see "Is x actually better than m?" below); `n` still has the best δ2/δ3.
- **Image distortion (noise, vignetting, grayscale) didn't uniformly hurt.**
  `n` and `m` were slightly *more* accurate on the distorted set; only `x`
  got worse.
- **Near-field objects are underestimated in distance by roughly 15 to 25%**
  across all three models. That's small enough to pass the δ1<1.25 threshold
  in some frames and fail it in others, which makes δ1 alone a noisy signal
  for this region; AbsRel is the steadier read.

Full methodology and caveats are below. This is one controlled benchmark,
not a verdict on the model.

## Methodology

**Dataset**: the van der Mark/TNO synthetic stereo driving dataset (2005,
MARS/PRESCAN simulator). 326 frames, known camera intrinsics, pixel-exact
disparity ground truth, and a distorted/noisy twin of the same 326 scenes
(sensor noise, lens vignetting, stereo calibration error). Not
redistributed here; see [`DATA.md`](DATA.md) for how to get it, the exact
camera model and disparity-to-depth conversion, and the scene's distance
range (outdoor but near-field-dominant, median ~9 m).

**Models**: Ultralytics shipped YOLO26's monocular depth task with five
checkpoints (`n/s/m/l/x`), metric-scale output, no calibration needed at
inference time, benchmarked by Ultralytics themselves on NYU Depth V2
(indoor) with a mention of KITTI, iBims-1, ETH3D and Make3D as additional
benchmarks, but no outdoor/driving numbers in the public docs. This
benchmark runs `yolo26n-depth`, `yolo26m-depth`, `yolo26x-depth` (`s` and
`l` skipped to keep the run scoped; n/m/x already spans the size range)
against that gap.

**Conditions**: `clean` (original RGB renders) vs. `distorted` (grayscale,
sensor noise, vignetting and calibration error, replicated to 3-channel for
inference), same 326 scenes and same ground truth, so this isolates imaging
robustness from scene difficulty.

**Metrics**: AbsRel, RMSE, δ1/δ2/δ3 (ratio-to-GT within 1.25/1.25²/1.25³),
SILog, matching Ultralytics' own metric definitions for direct
comparability with their published numbers. All aggregates are
**pixel-count-weighted** across frames, not frame-averaged. No scale or
shift correction is applied to the predictions before scoring; they're
compared to ground truth in meters exactly as the model outputs them. That
mirrors how Ultralytics evaluates a metric-depth model itself (unlike
scale-ambiguous models such as MiDaS, which conventionally get a per-image
scale correction before scoring), and it's the whole point of this
benchmark: to test whether the metric-scale claim holds up outside NYU, not
to flatter it with a correction it wasn't designed to need.

**Regions**: scored on `NonOcclusions`-masked pixels by default (excludes
pixels with unreliable stereo correspondence), and broken down further by
Road / Sky / Foreground / Background pixel-class masks (Foreground and
Background only exist for frames 0 to 99 in the source dataset). Sky is
excluded throughout since it carries no finite ground-truth depth in this
dataset.

**Test system**: NVIDIA GeForce GTX 1650 (4GB VRAM, driver 565.90), CUDA
12.1, PyTorch 2.5.1, single run. This is an entry-level GPU; treat the
latency numbers as specific to this machine, not a throughput benchmark.

**What this is not**: a real-world accuracy claim. This is a controlled,
idealized synthetic domain with no motion blur and simplified textures.
Treat it as a clean baseline, not a real-photo benchmark (see Roadmap).

## Results

### Accuracy vs. model size

| Model | Condition | AbsRel↓ | RMSE↓ | δ1↑ | δ2↑ | δ3↑ |
|---|---|---|---|---|---|---|
| n | clean | 0.239 | 6.28 | 0.589 | 0.919 | 0.978 |
| n | distorted | 0.231 | 6.49 | 0.611 | 0.915 | 0.977 |
| m | clean | 0.191 | 7.42 | 0.647 | 0.888 | 0.954 |
| m | distorted | 0.181 | 7.55 | 0.684 | 0.891 | 0.958 |
| x | clean | 0.194 | 5.91 | 0.650 | 0.911 | 0.969 |
| x | distorted | 0.200 | 7.16 | 0.609 | 0.864 | 0.951 |

<img src="eval/results/figures/01_accuracy_by_model.png" alt="accuracy by model" width="600">

### Is x actually better than m?

Not consistently, and that was surprising enough that I checked it wasn't a
bug before publishing it. Two things confirmed it's real:

- The checkpoints are genuinely different models: about 13MB / 6.4M params
  for `n`, 47MB / 23.3M params for `m`, and 115MB / 57.0M params for `x`,
  scaling exactly as expected. So this isn't "the wrong weights got loaded
  for one of them."
- I reran a fresh, independent script
  ([`eval/sanity_check_mx.py`](eval/sanity_check_mx.py), which shares no
  code with the main eval loop) on frames 100 to 129, a plain,
  unremarkable slice of the sequence chosen specifically to avoid frame 0
  (its latency is skewed by CUDA warmup, and it's the very first frame of
  the sequence) and the 10-25 window covered separately below. On that
  subset `x` clearly won: AbsRel 0.144 vs. `m`'s 0.191, δ1 0.769 vs. 0.680,
  a much bigger gap than the full-dataset numbers show.

So the real finding isn't "`m` and `x` are tied." It's that **the ranking
between them is scene-dependent**: `x` pulls ahead on some stretches of the
sequence and falls slightly behind on others, and the full 326-frame
average happens to land the two close together. If you're choosing between
them, that's a reason to test on data resembling your own use case rather
than trusting either model's aggregate score in isolation.

### By scene region

Road is consistently the easiest region (AbsRel 0.14 to 0.19); Background
is the hardest (AbsRel 0.26 to 0.35). Foreground is where it gets
interesting, see below.

<img src="eval/results/figures/02_region_breakdown.png" alt="region breakdown" width="600">

### Can this be trusted outdoors?

That was the real question behind this whole benchmark, so here's the
direct answer, region by region ("near" here is roughly under ~10-12 m,
"background/far" is roughly ~15 m and beyond, based on where this dataset's
own Foreground/Background pixel masks actually fall; the two overlap some
at the boundary, they're semantic categories, not a hard cutoff):

| Region | n AbsRel / δ1 | m AbsRel / δ1 | x AbsRel / δ1 |
|---|---|---|---|
| Foreground (~<12 m) | 0.254 / 0.407 | 0.413 / 0.052 | 0.398 / 0.074 |
| Background (~15 m+) | 0.350 / 0.437 | 0.308 / 0.391 | 0.259 / 0.539 |
| Road (all ranges) | 0.191 / 0.687 | 0.149 / 0.753 | 0.178 / 0.678 |

For foreground objects around ~12 m away specifically: error is about
**25% with the smallest model (`n`)**, closer to **40% with the larger
models (`m`, `x`)**.

AbsRel (average error) only tells part of it, though. δ1, the share of
pixels within 25% of the true depth, shows how *consistent* that error is,
and it's the more honest "can I trust this" number. By δ1: **road** holds
65-75% of pixels within 25% error across all three models, the one region
where "most pixels are roughly right" actually holds. **Foreground**, even
at its best (`n`), only reaches 41%, meaning more than half of near-field
pixels miss by more than a quarter, and `m`/`x` are far worse there (5-7%).
**Background** sits at 39-54% depending on model, under half for two of the
three.

So: **trust road-plane distance. Treat both near-field and far/background
metric distance as indicative, not reliable, on any of the three model
sizes.** `n` is the least-bad of the three for near-field objects (a
reversal of its usual last-place ranking), but "least-bad" still means most
near-field pixels are off by more than 25%. This is best read as a
coarse/relative depth cue off the road plane (closer-vs-farther, rough
scale) rather than a trustworthy absolute-distance measurement, at least on
this outdoor, near-field-heavy dataset.

### Speed vs. accuracy (median ms/frame)

| Model | Clean | Distorted |
|---|---|---|
| n | 16.1 ms | 14.7 ms |
| m | 30.6 ms | 30.7 ms |
| x | 69.2 ms | 69.4 ms |

Measured on the test system described in Methodology above (GTX 1650),
cross-checked against Ultralytics' own internal timing
([`eval/sanity_check_speed.py`](eval/sanity_check_speed.py)). Scales
cleanly with model size, as expected: `n` fastest, `x` slowest.

### The foreground story

δ1 on foreground (near-obstacle) pixels swings from about 99% to 5% across
neighboring frames for every model, not because the error is catastrophic,
but because it's *consistent*: predicted distance to close objects runs
roughly 15 to 25% short of ground truth, right on top of the δ1<1.25
pass/fail line. A fixed underlying bias flips the metric back and forth as
the tracked object's exact distance drifts frame to frame. AbsRel in this
region (0.25 to 0.47 across models) is the steadier number.

<img src="eval/results/figures/04_foreground_boundary_flip.png" alt="foreground boundary flip" width="600">

## Qualitative results

Frame 89 was picked because its average AbsRel across all three models
sits right at the dataset's median, so it's a typical frame rather than a
cherry-picked easy or hard one. It also happens to contain every scored
region in one shot: road markings straight ahead, a foreground car at
bottom-left, background building facades on both sides, and sky.

![panel frame 89 clean](eval/results/qualitative/panel_frame0089_clean.png)
![panel frame 89 distorted](eval/results/qualitative/panel_frame0089_distorted.png)

What stands out looking at these side by side:

- **`n`** gets the overall shape right (road, buildings, sky) but its
  far-field prediction is coarse: it paints almost the entire upper half of
  the frame, including the tall building facades, the same near-maximum-
  range yellow as the actual sky. It isn't wrong that those buildings are
  far away, it just doesn't resolve them as a distinct, slightly-nearer
  surface the way the ground truth (and `m`/`x`) do. That shows up directly
  in the error heatmap below as the largest red region of the three.
- **`m`** is the sharpest of the three here: the two building spires in the
  middle of the frame come through as distinct, slightly-nearer shapes
  against the far background, closely tracking the ground truth's
  silhouette, and the road gradient stays close to correct all the way to
  the horizon.
- **`x`** gets a similar overall result to `m`, buildings separated from
  the sky, road gradient close, but with softer, less textured edges. In
  this specific frame `m` and `x` are close enough that it's hard to call a
  clear winner by eye, consistent with the scene-dependent tie described
  above.
- Switching to the **distorted** version of the same frame (grayscale,
  sensor noise, vignetting), all three models keep essentially the same
  structure and the same relative ranking. `n`'s sky/building conflation is
  still there; `m` and `x` still separate the buildings cleanly. Distortion
  doesn't look like what's driving each model's particular weaknesses here;
  it's closer to a stable property of how each one has learned to read
  far-field structure.

Per-model error on the same frame (red = worse, dark gray = no ground truth):

![error heatmap](eval/results/qualitative/error_frame0089_all_models.png)

The error concentrates in the same places for all three models: the tall
building facades (hardest to place at the right distance) and the far end
of the road. `n`'s error patch on the buildings is visibly larger than
`m`'s or `x`'s; `m` and `x` are close to each other, again consistent with
the scene-dependent tie above.

Full driving-sequence demo (200 frames, YOLO26x-depth): input, ground
truth, and prediction side by side, labeled so it's clear which panel is
which even outside this README: [`depth_demo.mp4`](eval/results/media/depth_demo.mp4)

## Key findings

1. Outdoor/driving accuracy (δ1 around 0.59 to 0.65) sits well below
   Ultralytics' published indoor NYU numbers (0.88 to 0.93), an expected
   domain gap, now quantified.
2. There's no clean accuracy-vs-size curve across n to m to x on this
   dataset. `m` and `x` both clearly beat `n`, but which of `m` or `x` wins
   depends on the scene (confirmed independently, see "Is x actually better
   than m?"), so pick based on your latency budget, not an assumption that
   bigger always wins.
3. Robustness to sensor noise, vignetting and grayscale wasn't uniformly
   bad; worth re-checking on real noisy photos before generalizing either
   way.
4. Near-field distance is systematically underestimated by roughly 15 to
   25% in this dataset. If you need accurate close-range distance
   (collision avoidance, etc.), validate this specifically before relying
   on δ1 alone.
5. All three models correctly treat sky as maximum range, and road is by
   far the best-predicted region, consistent with a model trained on a
   broad, largely ground-plane-heavy image mix.
6. **Bottom line on trust**: only road-plane distance holds up as reliable
   here (65-75% of pixels within 25% error, all models). Both near-field
   and background metric distance are meaningfully less reliable on every
   model size, more of a coarse/relative depth cue than a number to act on
   directly, see "Can this be trusted outdoors?" above for the full
   region-by-region breakdown.

## Limitations

- Single synthetic dataset, single (older, low-texture-complexity)
  rendering style, not a substitute for real-world validation.
- Single inference run per condition; latency numbers aren't averaged over
  repeated trials, and were measured on an entry-level GPU (GTX 1650), not
  representative of throughput on other hardware.
- `s` and `l` checkpoints weren't run (scoped out to keep this phase
  small).
- Imgsz fixed at 512 to match the dataset's native resolution, not
  Ultralytics' own 768px benchmark setting, so the numbers aren't directly
  comparable to their throughput claims for that reason, though the model
  weights and accuracy definitions are identical.

## Reproduce it

```bash
pip install -r requirements.txt
# then get the dataset per DATA.md and place it at ./refrence/

cd eval
python run_eval.py --models n m x          # full 326-frame eval -> results/frame_metrics.csv
python aggregate.py                        # -> headline_accuracy.csv, region_breakdown.csv, latency.csv
python sanity_check_speed.py               # overwrites latency.csv with the verified subset numbers used above
python make_charts.py                      # -> results/figures/*.png (run after sanity_check_speed.py, see above)
python make_visuals.py                     # -> results/qualitative/*.png, results/media/*
python sanity_check_mx.py                  # optional: independent re-check of the m-vs-x result
```

`gt_loader.py` and `metrics.py` are the reusable pieces if you want to
point this at a different dataset or model.

## What's next

Next step is trying other monocular depth models against this same
benchmark, to see whether something else does better than YOLO26-depth on
this outdoor domain, rather than treating this one model's numbers as the
final word.

## Acknowledgments & license

- Dataset: van der Mark / TNO MARS-PRESCAN synthetic stereo driving
  dataset (2005). See [`DATA.md`](DATA.md) for source and terms. Not
  redistributed in this repository.
- Model: [Ultralytics YOLO26-depth](https://docs.ultralytics.com/tasks/depth),
  weights downloaded via the `ultralytics` package, unmodified.
- Code in this repository: MIT, see [`LICENSE`](LICENSE).
