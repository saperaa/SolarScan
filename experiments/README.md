# Experiments

- `experiment_log.csv` — one row per run. Columns: run_id, date (YYYY-MM-DD), author
  (GitHub username), pipeline, stage, method, params (JSON), seed, time_s, metric_name,
  metric_value_dev, notes.
- `runs/` — ignored per-image evaluator output and failure summaries; do not commit raw data.
- `figures/` — figures used in the report (stage-by-stage images, spectra, plots).
- Tuning is one factor at a time from a fixed reference configuration, on the dev set only.
- Evaluate the held-out test manifest once, after the final configuration has been selected.

## Baselines (Phase 2)

Run both baselines on the dev split and append their rows to `experiment_log.csv`:

```
python -m src.run_baselines --image-dir <trainval JPEGImages> \
    --annotation-dir <trainval Annotations> --author <github-username>
```

Per-image CSVs and summaries go to `experiments/runs/<date>-<baseline>/` (git-ignored);
commit only the log rows.

## Studies

- Segmentation threshold and detector studies (full dev, about 40 min on 2 cores):
  `python -m src.segmentation_study --study all --image-dir <trainval JPEGImages>
  --annotation-dir <trainval Annotations> --author <github-username> --workers 2`.
- Block diagrams of Pipelines A–C (from the configs): `python -m src.block_diagrams`.
- Restoration PSNR per noise type: `python -m src.psnr_study --out experiments/psnr_<name>.csv`.
  Synthetic runs are dry runs only; log real dev-set runs in `experiment_log.csv`.
- Morphology studies, full dev set (role 6):

  ```
  python -m src.morphology_study --study all --image-dir <trainval JPEGImages> \
      --annotation-dir <trainval Annotations> --author <github-username> --workers 2
  ```

  `--study element` evaluates `baseline_simple` with square/disk openings at sizes 3, 5
  and 7 (6 runs). `--study order` is **Ablation 4**: the Pipeline A reference with a 3 px
  disk opening and a 5 px disk closing, opening-then-closing vs closing-then-opening
  (2 runs). `all` runs both. The default is every ID in `dev.txt`; `--sample-size N`
  evaluates a seeded N-image sample instead, which is a smoke test, not a result.
- Resolution and gray-level study, full dev set (role 2):

  ```
  python -m src.resolution_study --image-dir <trainval JPEGImages> \
      --annotation-dir <trainval Annotations> --author <github-username> --workers 2
  ```

  Runs both baselines at full vs half resolution (`src.data.downsample`, factor 2) and
  256 vs 64 gray levels (`src.data.quantize_gray_levels`): 2 × 4 runs. Masks and boxes
  are mapped back to the original size, so every variant is scored against the same
  full-resolution annotations. Rows have stage `data` and method `full-256`, `half-64`, …
- Report tables from logged runs (nothing is re-run): `python -m src.results_table
  --row "LABEL=<run_id or pipeline>" … --out report/tables/<name>.md`.
- Each study writes per-image results to `experiments/runs/<run_id>/` (git-ignored) and
  appends one row per metric to `experiment_log.csv`. `src.evaluate` also accepts
  `--limit N` for quick deterministic checks.

## Dev baseline results (26 Nov 2026)

`python -m src.run_baselines` on all 3,150 dev images (8 in-scope classes). Full rows in
`experiment_log.csv`; per-image CSVs were written to `experiments/runs/` (git-ignored).

| Baseline | Box-union IoU (mean ± std) | F1 @ IoU 0.3 | Count error | Boxes per image (median) | Time / image |
|---|---|---|---|---|---|
| 1 — threshold 127 | 0.273 ± 0.371 | 0.001 | 1,789.6 | 1,544 | 0.05 s |
| 2 — Otsu + 3×3 opening | 0.273 ± 0.370 | 0.008 | 93.0 | 106 | 0.03 s |

Reading: only 4 dev images are defect-free, and both baselines mark most of the cell dark,
so the union box covers the defect (IoU ≈ 0.27) while almost every individual box is a false
positive (F1 ≈ 0). Opening cuts the box count 17×, but doesn't fix localisation. These are
the numbers Pipelines A–C must beat: fewer, tighter boxes.

## Segmentation studies (14 Dec 2026, Phase 4)

`python -m src.segmentation_study --study all --workers 2` on all 3,150 dev images. Reference:
Pipeline A (contrast stretch 1–99 %, 5×5 Gaussian σ = 1, 3×3 square opening, min_area 20,
scaled to the image width); only the segmentation method changes. Edge methods binarise the
rescaled strength with Otsu. Rows in `experiment_log.csv` (stage `segmentation`).

| Study | Method | Box-union IoU (mean ± std) | F1 @ 0.3 | Precision | Recall | Count error | Time / image |
|---|---|---|---|---|---|---|---|
| Threshold | Global, T = 127 | 0.273 ± 0.371 | 0.013 | 0.006 | 0.250 | 64.7 | 0.10 s |
| Threshold | **Otsu** | 0.273 ± 0.370 | **0.013** | 0.007 | 0.215 | **51.7** | 0.10 s |
| Threshold | Adaptive mean (51, C = 5) | 0.188 ± 0.313 | 0.006 | 0.003 | 0.607 | 322.2 | 0.12 s |
| Threshold | Otsu, busbars removed (Hough) | **0.301** ± 0.409 | 0.010 | 0.005 | 0.235 | 79.3 | 0.27 s |
| Detector | Sobel | 0.061 ± 0.110 | 0.002 | 0.001 | 0.090 | 180.5 | 0.13 s |
| Detector | Prewitt | 0.061 ± 0.112 | 0.002 | 0.001 | 0.090 | 179.3 | 0.14 s |
| Detector | Roberts | 0.057 ± 0.118 | 0.001 | 0.001 | 0.080 | 195.5 | 0.12 s |
| Detector | Line detector (4 directions) | 0.029 ± 0.063 | 0.000 | 0.000 | 0.010 | 233.6 | 0.19 s |
| Detector | LoG, σ = 2 | 0.062 ± 0.150 | 0.001 | 0.001 | 0.125 | 392.7 | 0.17 s |

Reading:

- **Otsu is the threshold to keep.** It matches global thresholding on IoU, has the best F1 and
  the lowest count error (51.7, vs 93.0 for Baseline 2): Pipeline A's preprocessing plus Otsu
  removes 44 % of the false regions of the baseline. Adaptive thresholding finds the most
  defects (recall 0.61) but marks so much texture that precision and count error collapse.
- **Removing busbars helps localisation, not counting.** IoU rises from 0.273 to 0.301 because
  the union box stops covering the grid lines, but some defects that touch a busbar are cut
  away, so F1 drops. It also costs 2.6× the time (Hough per image).
- **Edge detectors do not suit this task on their own.** Gradient and LoG responses are
  strongest on busbars, fingers and cell borders, so after Otsu the mask is mostly grid
  outlines; boxes no longer cover defect interiors (IoU 0.03–0.06). Sobel and Prewitt are
  equivalent; Roberts (2×2) is slightly worse; the line detector is the worst.
- Decision for tuning: Pipeline A keeps Otsu (threshold factor closed). Pipeline B's adaptive
  threshold needs a larger block or C before it can compete; tune those two next. Busbar
  removal goes into Ablation 2 next to the frequency-domain notch.
- Times are per image with two studies running in parallel on 2 CPU cores.

## Pipeline A vs baselines (full dev, Phase 4)

All three rows are full-dev runs already in `experiment_log.csv`. Pipeline A is the
`pipeline_a-threshold-otsu` run of the segmentation study: its parameters are exactly
`configs/pipeline_a.yaml` (contrast stretch 1–99 %, 5×5 Gaussian σ = 1, Otsu, 3×3 square
opening, min_area 20, scaled to the image width). Regenerate with:

```
python -m src.results_table \
    --row "Baseline 1 — threshold 127=2026-11-26-baseline_trivial" \
    --row "Baseline 2 — Otsu + 3×3 opening=2026-11-26-baseline_simple" \
    --row "Pipeline A=2026-12-14-pipeline_a-threshold-otsu" \
    --out report/tables/pipeline_a_vs_baselines.md
```

| Pipeline | Box-union IoU (mean ± std) | F1 @ 0.3 | Precision @ 0.3 | Recall @ 0.3 | F1 @ 0.5 | Count error | Time / image (s) |
|---|---|---|---|---|---|---|---|
| Baseline 1 — threshold 127 | 0.273 ± 0.371 | 0.001 | 0.000 | 0.314 | 0.001 | 1,789.6 | 0.06 |
| Baseline 2 — Otsu + 3×3 opening | 0.273 ± 0.370 | 0.008 | 0.004 | 0.215 | 0.007 | 93.0 | 0.03 |
| **Pipeline A** | 0.273 ± 0.370 | **0.013** | **0.007** | 0.214 | **0.012** | **51.7** | 0.10 |

Reading:

- Pipeline A beats both baselines on every box-level metric: F1 @ 0.3 rises from 0.008 to
  0.013 (+63 %) and the count error falls from 93.0 to 51.7 (−44 %), at the same recall.
  Contrast stretching and smoothing before Otsu, and the larger scaled `min_area`, remove
  many of the small false regions that Baseline 2 still keeps.
- Box-union IoU does not move (0.273): all three still mark most of the cell dark, so the
  union of predicted boxes covers the whole cell and IoU equals the defect's share of it.
  Pipeline A improves *which* boxes it finds, not the overall dark area; localisation needs
  busbar removal or a local threshold (Pipelines B and C, Ablation 2).
- F1 stays far below 0.1: precision (0.007) is the bottleneck, not recall. This is what the
  morphology study and Ablation 4 target next.

## Tuning Pipelines A, B, C (16–17 Dec 2026, Phase 4)

`python -m src.tune` changes one factor at a time from `configs/pipeline_<x>.yaml` on a
seeded sample of 600 dev images (seed 0), keeps the best value and moves on. Rule, fixed
before running: highest box-union IoU; within 0.005 IoU, highest F1 @ 0.3, then lowest count
error. `min_area` kept improving at the edge of its range, so it was extended (`--extend`)
up to 51,200 px (5 % of a 1024² cell). Every candidate is in `experiment_log.csv` (stage
`tuning`); the search log is the header of each file in `configs/tuned/`.

### The whole-cell failure and the cell mask

The first tuning round "won" with a degenerate Pipeline A: Otsu on a dark-objects mask
also marks the black frame around the cell, the frame joins every dark region into one
component, and the pipeline returned the whole image (0, 0, 1023, 1023) on every image.
Because 31 % of dev images have a ground-truth box covering ≥ 60 % of the cell, that box
scores a box-union IoU of 0.27, the same as the baselines. Those runs are kept in the log
with run IDs ending `-preroi` and the note `SUPERSEDED`; they are not results.

The fix is a cell mask (`segmentation: {roi: cell, roi_margin: <px>}`,
`src.segmentation.cell_roi`): rows and columns where at least 20 % of pixels are above
Otsu span the cell, and the rectangle is shrunk by `roi_margin` (scaled with image width).
Every pipeline now uses it, and the tuning was redone with the margin as the first factor.

| Pipeline | Changed from the starting config |
|---|---|
| A | cell mask, margin 40; Gaussian 5 → 7; opening square 3 → disk 7; min_area 20 → 51,200 |
| B | cell mask, margin 20; median 3 → 7; adaptive C 5 → 10, block 51 → 201; opening 3 → 7; min_area 20 → 51,200 |
| C | cell mask, margin 20; flatten ksize 101 → 201; adaptive block 51 → 201; closing 5 → 7; min_area 30 → 51,200 |

Tuned configs on the 600-image sample (selection) and Pipeline A on the **full dev set**
(3,150 images, `python -m src.tune --confirm --pipelines a`):

| Pipeline | Images | Box-union IoU (mean ± std) | F1 @ 0.3 | Precision | Recall | F1 @ 0.5 | Count error | Time / image |
|---|---|---|---|---|---|---|---|---|
| Baseline 2 | 3,150 | 0.273 ± 0.370 | 0.008 | 0.004 | 0.215 | 0.007 | 93.0 | 0.03 s |
| Pipeline A tuned | 600 | 0.188 ± 0.369 | 0.208 | 0.785 | 0.120 | 0.204 | 1.4 | 0.11 s |
| Pipeline B tuned | 600 | 0.180 ± 0.366 | 0.204 | 0.826 | 0.117 | 0.190 | 1.4 | 0.73 s |
| Pipeline C tuned | 600 | 0.186 ± 0.341 | 0.121 | 0.122 | 0.120 | 0.110 | 1.0 | 0.81 s |
| **Pipeline A tuned** | **3,150** | **0.194** ± 0.372 | **0.209** | **0.810** | 0.120 | **0.204** | 1.5 | 0.12 s |

Reading:

- **Final pipeline: `configs/tuned/pipeline_a.yaml`.** By the rule, A has the highest IoU
  on the sample; C is within 0.005 but A's F1 is much higher (0.208 vs 0.121). The full-dev
  numbers match the sample, so the sample did not mislead the selection. A is also 6–7×
  faster than B and C. (The full-dev confirmation of B and C was cut by two workspace
  restarts; with A selected on the sample, it is not needed for the decision.)
- **Lower IoU than the baselines, but a real detector.** The baselines' 0.273 comes from
  covering the whole cell. Tuned A reports few boxes and 81 % of them are correct at IoU 0.3
  (the baselines: under 1 %); the count error falls from 93 to 1.5 per image.
- **What A finds:** large dark regions, mainly black cores and large dark cracked areas.
  With a 51,200 px minimum area (a 226 × 226 px square on a 1024² cell) small dark regions
  are never reported, such as finger interruptions, thin cracks and star cracks, which is
  why recall is 0.12. `report/figures/qualitative_final.png` shows both cases. The report
  states this limit.
- Times are with two runs in parallel on 2 CPU cores.

## Final test run (17 Dec 2026, Phase 5)

`configs/tuned/pipeline_a.yaml` on the 1,000 locked test images, run once with
`python -m src.main_experiment --split test --final` (stage `final-test`; the tool skips
runs already logged, so the run interrupted by a workspace restart resumed without
repeating any image set):

| Condition | Box-union IoU | Precision @ 0.3 | Recall @ 0.3 | F1 @ 0.3 | Count error |
|---|---|---|---|---|---|
| Clean | 0.174 | 0.865 | 0.104 | 0.185 | 1.57 |
| Gaussian σ = 5 (3 seeds) | 0.181 | | | 0.194 | 1.57 |
| Gaussian σ = 15 (3 seeds) | 0.189 | | | 0.202 | 1.56 |
| Gaussian σ = 30 (3 seeds) | 0.192 | | | 0.204 | 1.55 |

Spread across seeds is below 0.001. Test F1 (0.185) is close to dev (0.209), so the tuning
did not overfit the dev sample. Noise does not hurt the pipeline; scores rise slightly with
σ, likely because noise breaks thin dark texture into pieces the area filter removes.
`python -m src.report_numbers` writes these numbers into `report/results_numbers.tex`.

Same experiment on the **dev split** (stage `main-dev`, 3,150 images, 3 seeds per level):

| Condition | Box-union IoU | Precision @ 0.3 | Recall @ 0.3 | F1 @ 0.3 | Count error |
|---|---|---|---|---|---|
| Clean | 0.194 | 0.810 | 0.120 | 0.209 | 1.45 |
| Gaussian σ = 5 | 0.233 | 0.845 | 0.145 | 0.247 | 1.41 |
| Gaussian σ = 15 | 0.234 | 0.853 | 0.145 | 0.248 | 1.42 |
| Gaussian σ = 30 | 0.235 | 0.851 | 0.146 | 0.249 | 1.42 |

Both splits move the same way: any noise raises precision and recall slightly, and most of
the change already happens at σ = 5. The jump is larger on dev (+0.04 F1) than on test
(+0.01). We did not investigate the cause; the size of the step at σ = 5 suggests the
noise changes how the cell mask or the Otsu threshold behave on some images rather than
the defects themselves.
## Enhancement, kernel-size and flattening studies (Yousef, 17 Dec 2026, Phase 4)

All on the full dev split (3,150 images) with the **reference** Pipeline A
(`configs/pipeline_a.yaml`, before tuning and the cell mask), changing one stage only.
On this reference pipeline every image gets a whole-image box, so box-union IoU is
≈ 0.273 for every variant and does not separate them; recall, F1 @ 0.3 and count error do.
Files: `experiments/final_enhancement_comparison/`, `final_kernel_size_study/`,
`final_ablation_study/`; enhancement rows are in `experiment_log.csv` (stage `enhancement`).

| Enhancement (replaces contrast stretch) | Recall @ 0.3 | F1 @ 0.3 | Count error |
|---|---|---|---|
| Contrast stretch (reference) | 0.214 | 0.013 | 51.7 |
| Gamma | 0.212 | **0.016** | **41.8** |
| Histogram equalization | 0.355 | 0.011 | 104.0 |
| CLAHE | 0.483 | 0.015 | 110.0 |
| Background flattening | **0.717** | 0.011 | 216.4 |

| Smoothing kernel | Recall @ 0.3 | F1 @ 0.3 | Count error |
|---|---|---|---|
| Mean 3 / 5 / 7 | 0.214 / 0.214 / 0.217 | 0.013 / 0.016 / **0.023** | 53.7 / 42.4 / **29.0** |
| Gaussian 3 / 5 / 7 | 0.215 / 0.214 / 0.214 | 0.013 / 0.013 / 0.013 | 55.0 / 51.7 / 51.1 |

Flattening ablation (flatten ksize 31, otherwise the reference pipeline): recall @ 0.3
rises from 0.214 to **0.721**, but false positives rise from 167k to 974k and count error
from 51.7 to 308.8. Box-union IoU changes by +0.001, which is noise.

Reading: local-contrast methods (CLAHE, flattening) expose most defects but also all the
cell texture, so on their own they lower precision; the stronger mean smoothing removes
texture and is the only change that raises F1. This is why the tuned pipelines keep a
global enhancement, smooth harder (Gaussian 7) and remove small regions with a large
`min_area`. The enhancement study is reproducible with `python -m src.enhancement_study`; the
kernel-size study and flattening ablation with `python -m src.smoothing_flatten_study
--study all` (written afterwards by Mohamed; its full-dev rerun on 18 Dec matches Yousef's
numbers exactly, e.g. mean 7×7 count error 29.0, flattening 308.8).

## Morphology studies and failure analysis (18 Dec 2026, Phase 5)

`python -m src.morphology_study --study all` (Abdelrahman's script) on the full dev set:

| Opening (Otsu baseline) | F1 @ 0.3 | Count error |
|---|---|---|
| square 3 / 5 / 7 | 0.008 / 0.012 / 0.012 | 93.0 / 54.9 / 52.5 |
| disk 3 / 5 / 7 | 0.006 / 0.010 / 0.014 | 117.0 / 67.8 / 46.9 |

Ablation 4 (Pipeline A reference, 3 px disk opening + 5 px disk closing): open→close
F1 0.0143, count error 41.7; close→open F1 0.0142, count error 41.8. The order does not
matter here.

`python -m src.failure_analysis --config configs/tuned/pipeline_a.yaml` (dev only) writes
`experiments/failure_analysis.csv`: recall at IoU 0.3 per class and per box size. The final
pipeline finds 88 % of black cores (641 / 729), 2 % of short circuits and no box of the
other six classes; by size, 62 % of boxes covering over 20 % of the image and none under
5 %. Lowest-IoU dev images with defects: img000831, img001476, img001709, img002385,
img002630, img000470, img000501, img000879, img002379, img002415.
