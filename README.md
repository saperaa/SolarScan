# SolarScan

[![CI](https://github.com/saperaa/SolarScan/actions/workflows/ci.yml/badge.svg)](https://github.com/saperaa/SolarScan/actions/workflows/ci.yml)

Training-free localization of defects in solar-cell electroluminescence (EL) images
using classical digital image processing only (no neural networks).

CSE281 Digital Image Processing — course project, Alamein International University.

## Problem statement

A PV manufacturer or solar-farm operator inspects electroluminescence (EL) images of solar
cells to find defective cells before they reduce a module's power output. EL images are taken
while the cell is electrically biased, so active silicon glows and defects (cracks, finger
interruptions, black cores) appear as dark regions. SolarScan takes one raw grayscale EL cell
image and outputs the number of defect regions, a bounding box for each, and the defect area
as a percentage of the cell area. A missed defect leaves a power-losing cell in service; a
false alarm sends a good cell to manual re-inspection. The pipeline must therefore be
reliable in both directions, which is why we report both recall-sensitive and
precision-sensitive metrics.

Full details: [`docs/problem_statement.md`](docs/problem_statement.md)

## Dataset

**PVEL-AD** (Su, Zhou, Chen, *IEEE Trans. Ind. Inform.*, 2022) — 36,543 near-infrared EL
images of polycrystalline solar cells with bounding-box annotations for 12 defect classes.
Access is granted for research and academic use through a signed request form.
See [`docs/dataset_card.md`](docs/dataset_card.md) and [`data/README.md`](data/README.md).

Raw data is **not** stored in git.

## Metrics

| Role | Metric |
|------|--------|
| Primary | Per-image IoU between the union of predicted boxes and the union of ground-truth boxes |
| Secondary | Detection precision / recall / F1 at IoU ≥ 0.3; absolute count error per image |
| Paper-compatible | mAP@0.5 (requires a confidence score per box) |

Definitions and edge cases: [`docs/metrics.md`](docs/metrics.md)

## Repository structure

Target layout. Each `src/` file is created by the member who owns it (see
[`docs/roles.md`](docs/roles.md)); files appear as their pull requests are merged.

```
SolarScan/
├── README.md
├── requirements.txt       pinned package versions
├── configs/               one file per pipeline configuration
├── data/                  download / preparation instructions (no raw data in git)
├── docs/                  problem statement, dataset card, metrics, roles, work plan
├── notebooks/             01_image_analysis.ipynb, 02_results.ipynb
├── src/
│   ├── data.py            loading, splitting, controlled degradation
│   ├── metrics.py         MSE, PSNR, IoU, count error
│   ├── baselines.py       NumPy global threshold for Baseline 1
│   ├── enhancement.py     point operations, histograms, spatial filters
│   ├── restoration.py     noise models and restoration filters
│   ├── frequency.py       DFT, spectrum, frequency-domain filters
│   ├── psnr_study.py      restoration PSNR-per-noise-type study
│   ├── run_baselines.py   run + log both baselines on dev (Phase 2)
│   ├── lock_test_split.py lock the held-out test sample once
│   ├── segmentation.py    edge detection, thresholding, Hough transform
│   ├── morphology.py      morphological operations, hole filling, measurement
│   ├── pipeline.py        baselines and Pipelines A, B, C
│   ├── evaluate.py        test-set metrics and failure analysis
│   └── run_pipeline.py    full pipeline on a raw image
├── tests/                 unit tests (hand-worked examples)
├── experiments/           experiment log (CSV) and saved figures
├── app/                   demo application
└── report/                report PDF and slides
```

## Setup

```bash
git clone https://github.com/saperaa/SolarScan.git
cd SolarScan
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```

## Usage

```bash
# Run one image and optionally save every stage and the box overlay.
python -m src.run_pipeline --image path/to/cell.jpg --config configs/tuned/pipeline_a.yaml \
  --output-dir experiments/runs/single-image

# Evaluate only IDs from a locked development/test manifest.
python -m src.evaluate --image-dir path/to/JPEGImages \
  --annotation-dir path/to/Annotations --config configs/tuned/pipeline_a.yaml \
  --ids-file data/splits/dev.txt --output-dir experiments/runs/pipeline-c-dev

# Launch the local Gradio demo.
python -m app.app --config configs/tuned/pipeline_a.yaml
```

Evaluation writes per-image metrics and a summary under the ignored `experiments/runs/`
directory. Use the held-out test manifest only for the final evaluation.

Reproduce the final test metrics in one command (prints mean IoU 0.174, F1 @ 0.3 0.185,
count error 1.571 and writes the per-image table; nothing is tuned or logged):

```bash
python -m src.evaluate --config configs/tuned/pipeline_a.yaml --ids-file data/splits/test.txt \
  --image-dir path/to/test/JPEGImages --annotation-dir path/to/test/Annotations \
  --output-dir experiments/test_eval/pipeline_a
```

The logged final run with the noise levels and seeds was made once with
`python -m src.main_experiment --config configs/tuned/pipeline_a.yaml --split test --final`;
it refuses to run again once the log holds a complete test run.

## Results

Final pipeline: `configs/tuned/pipeline_a.yaml` (tuned Pipeline A with the cell-region
mask), selected on the development split only. Test split: 1,000 locked images, per-image
values in `experiments/test_per_image.csv`. P, R and F1 at box IoU 0.3; count error is
the mean absolute difference between predicted and true defect counts.

| Method (test, 1,000 images) | IoU (mean ± std) | Precision | Recall | F1 | Count error | Time / image |
|--------|------------------|-----------|--------|----|-------------|--------------|
| Baseline 1 — threshold 127 | 0.218 ± 0.344 | 0.000 | 0.310 | 0.001 | 1231.4 | 0.07 s |
| Baseline 2 — Otsu + 3×3 opening | 0.218 ± 0.344 | 0.004 | 0.200 | 0.007 | 94.1 | 0.06 s |
| **Final pipeline (tuned A)** | 0.174 ± 0.360 | **0.865** | 0.104 | **0.185** | **1.57** | 0.14 s |

The baselines' higher IoU comes from marking most of the cell on every image, not from
finding defects (precision under 0.4 %). The final pipeline finds large dark defects,
mainly black cores, and misses thin and small ones; see `report/report.pdf` (Sections 5
and 7) and `experiments/README.md` for the full studies, ablations and failure analysis.

Deliverables in `report/`: `report.pdf`, `SolarScan_Final_Presentation.pptx`,
`SolarScan_Demo.mp4` (recorded walkthrough; the live demo is `python -m app.app`).

## Beyond the requirements (bonus)

| Item | Evidence | Command |
|------|----------|---------|
| Unit tests with CI | 356 tests, flake8, repository checks and a smoke run of every config in GitHub Actions on every push and pull request ([workflow](.github/workflows/ci.yml), [run history](https://github.com/saperaa/SolarScan/actions/workflows/ci.yml)) | `pytest -q` |
| Deployed public demo | https://solarscan-taupe.vercel.app (code on the `website` branch) | — |
| Second dataset (ELPV, 2,624 cells) | `experiments/elpv_results.csv`; accuracy 0.69, F1 0.44, mono-Si precision 0.94 | `python -m src.generalization --elpv-dir <elpv>/src/elpv_dataset/data` |
| Lossless compression of the output mask | `experiments/compression.json`: RLE ratio 51.2, RLE + Huffman 153.3 (3,150 dev masks) | `python -m src.compression --image-dir <trainval JPEGImages>` |
| Speed optimization | `experiments/speed_benchmark.json`: separable Gaussian, identical outputs on 3,150 dev images, 1.61× faster | `python -m src.speed_benchmark --image-dir <trainval JPEGImages>` |

## Team

See [`docs/roles.md`](docs/roles.md). Workflow rules: [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Citation

```
B. Su, Z. Zhou, and H. Chen, "PVEL-AD: A Large-Scale Open-World Dataset for Photovoltaic
Cell Anomaly Detection," IEEE Trans. Ind. Inform., 2022, doi: 10.1109/TII.2022.3162846.
```
