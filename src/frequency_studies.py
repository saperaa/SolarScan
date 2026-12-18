"""Cutoff study and Ablations 2 & 3 on the full dev split (Member 4).

Runs:
1. Cutoff study: Butterworth & Gaussian low-pass at 3 D0 values (30, 60, 120)
   inside Pipeline B on all 3,150 dev images, plus visual figures (including
   Ideal low-pass ringing) saved to experiments/figures/.
2. Ablation 2: Spatial vs. frequency smoothing (Pipeline B), and Pipeline C
   with vs. without the busbar notch on all 3,150 dev images.
3. Ablation 3: Arithmetic mean vs. median filter under salt-and-pepper noise
   (0.05, 0.15) inside Pipeline B on all 3,150 dev images.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import datetime as dt
import json
import os
from pathlib import Path
import time
from collections.abc import Sequence

import numpy as np

from src import frequency
from src.config import load_pipeline_config
from src.data import IN_SCOPE_CLASSES, add_noise, load_annotations, load_image
from src.evaluate import (
    EvaluationRecord,
    EvaluationSummary,
    IOU_THRESHOLDS,
    _build_summary,
    _index_directory,
    _precision_recall_f1,
    _select_ids,
    read_ids_file,
    write_evaluation,
)
from src.metrics import box_union_iou, count_error, detection_prf
from src.pipeline import run as run_pipeline
from src.run_baselines import append_log, summary_rows

CUTOFF_D0_VALUES = (30.0, 60.0, 120.0)
SP_NOISE_LEVELS = (0.05, 0.15)
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}

_WORKER_DATA: dict[str, tuple[np.ndarray, list[tuple[int, int, int, int]], list[str]]] = {}


def _init_worker(
    items: list[tuple[str, str, str]], classes: frozenset[str]
) -> None:
    """Preload images and ground-truth boxes once per worker process."""
    for image_id, img_path, ann_path in items:
        image = load_image(img_path)
        gt = [
            (name, box)
            for name, box in load_annotations(ann_path)
            if name in classes
        ]
        _WORKER_DATA[image_id] = (
            image,
            [box for _, box in gt],
            [name for name, _ in gt],
        )


def _eval_one(task: tuple[str, dict, float | None]) -> EvaluationRecord:
    """Evaluate one preloaded image in a worker process."""
    image_id, config, sp_level = task
    image, gt_boxes, gt_classes = _WORKER_DATA[image_id]
    inp = (
        add_noise(image, "salt_pepper", sp_level, seed=int(config.get("seed", 0)))
        if sp_level is not None
        else image
    )
    start = time.perf_counter()
    result = run_pipeline(inp, config)
    elapsed = time.perf_counter() - start

    per_thr = [
        detection_prf(result.boxes, gt_boxes, iou_thr=thr) for thr in IOU_THRESHOLDS
    ]
    (
        (tp_03, fp_03, fn_03, p_03, r_03, f1_03),
        (tp_05, fp_05, fn_05, p_05, r_05, f1_05),
    ) = [(*c, *_precision_recall_f1(*c)) for c in per_thr]

    return EvaluationRecord(
        image_id=image_id,
        box_union_iou=box_union_iou(result.boxes, gt_boxes, image.shape),
        count_error=count_error(len(result.boxes), len(gt_boxes)),
        predicted_count=len(result.boxes),
        ground_truth_count=len(gt_boxes),
        predicted_boxes=json.dumps(result.boxes),
        ground_truth_boxes=json.dumps(gt_boxes),
        ground_truth_classes=json.dumps(gt_classes),
        time_s=elapsed,
        tp_iou_0_3=tp_03,
        fp_iou_0_3=fp_03,
        fn_iou_0_3=fn_03,
        precision_0_3=p_03,
        recall_0_3=r_03,
        f1_0_3=f1_03,
        tp_iou_0_5=tp_05,
        fp_iou_0_5=fp_05,
        fn_iou_0_5=fn_05,
        precision_0_5=p_05,
        recall_0_5=r_05,
        f1_0_5=f1_05,
    )


def make_cutoff_configs(
    base_b: dict, d0_values: Sequence[float] = CUTOFF_D0_VALUES
) -> list[dict]:
    """Build Pipeline B variants replacing spatial restoration with low-pass filters."""
    configs = []
    for kind in ("butterworth", "gaussian"):
        for d0 in d0_values:
            cfg = copy.deepcopy(base_b)
            cfg.pop("restoration", None)
            op = {"op": "lowpass", "kind": kind, "d0": float(d0)}
            if kind == "butterworth":
                op["n"] = 2
            cfg["frequency"] = [op]
            cfg["name"] = f"cutoff_{kind}_d0_{int(d0)}"
            configs.append(cfg)
    return configs


def make_ablation2_configs(base_b: dict, base_c: dict) -> list[dict]:
    """Build Ablation 2 configs: spatial vs frequency smoothing, and C +/- notch."""
    b_spatial = copy.deepcopy(base_b)
    b_spatial["name"] = "ablation2_spatial_median3"

    b_freq = copy.deepcopy(base_b)
    b_freq.pop("restoration", None)
    b_freq["frequency"] = [{"op": "lowpass", "kind": "butterworth", "d0": 60.0, "n": 2}]
    b_freq["name"] = "ablation2_freq_butterworth_d0_60"

    c_with_notch = copy.deepcopy(base_c)
    c_with_notch["frequency"] = [{"op": "notch", "target": "busbars"}]
    c_with_notch["name"] = "ablation2_pipeline_c_with_notch"

    c_no_notch = copy.deepcopy(base_c)
    c_no_notch.pop("frequency", None)
    c_no_notch["name"] = "ablation2_pipeline_c_without_notch"

    return [b_spatial, b_freq, c_with_notch, c_no_notch]


def make_ablation3_configs(base_b: dict) -> list[dict]:
    """Build Ablation 3 configs: median vs arithmetic_mean inside Pipeline B."""
    b_median = copy.deepcopy(base_b)
    b_median["restoration"] = [{"op": "median", "size": 3}]
    b_median["name"] = "ablation3_sp_median3"

    b_mean = copy.deepcopy(base_b)
    b_mean["restoration"] = [{"op": "arithmetic_mean", "size": 3}]
    b_mean["name"] = "ablation3_sp_mean3"

    return [b_median, b_mean]


def render_cutoff_figures(
    sample_image: np.ndarray,
    figures_dir: str | Path,
    d0_values: Sequence[float] = CUTOFF_D0_VALUES,
) -> tuple[Path, Path]:
    """Save cutoff comparison grid and ideal low-pass ringing figure."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        import matplotlib.pyplot as plt

    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = sample_image.shape[1] / 1024.0
    scaled_d0 = [d0 * scale for d0 in d0_values]

    fig, axes = plt.subplots(2, len(scaled_d0) + 1, figsize=(16, 8))
    for row, kind in enumerate(("butterworth", "gaussian")):
        axes[row, 0].imshow(sample_image, cmap="gray", vmin=0, vmax=255)
        axes[row, 0].set_title("Original")
        axes[row, 0].axis("off")
        for col, (d0_ref, d0_img) in enumerate(zip(d0_values, scaled_d0), start=1):
            if kind == "butterworth":
                h = frequency.butterworth_lowpass(sample_image.shape, d0_img, n=2)
            else:
                h = frequency.gaussian_lowpass(sample_image.shape, d0_img)
            filtered = frequency.apply_frequency_filter(sample_image, h)
            axes[row, col].imshow(filtered, cmap="gray", vmin=0, vmax=255)
            axes[row, col].set_title(f"{kind.capitalize()} D0={int(d0_ref)}")
            axes[row, col].axis("off")
    fig.suptitle("Low-Pass Cutoff Study (Butterworth n=2 vs Gaussian)", fontsize=13)
    plt.tight_layout()
    cutoff_path = out_dir / "cutoff_comparison.png"
    fig.savefig(cutoff_path, dpi=180)
    plt.close(fig)

    d0_low = scaled_d0[0]
    ideal_img = frequency.apply_frequency_filter(
        sample_image, frequency.ideal_lowpass(sample_image.shape, d0_low)
    )
    butter_img = frequency.apply_frequency_filter(
        sample_image, frequency.butterworth_lowpass(sample_image.shape, d0_low, n=2)
    )
    gauss_img = frequency.apply_frequency_filter(
        sample_image, frequency.gaussian_lowpass(sample_image.shape, d0_low)
    )

    fig2, ax2 = plt.subplots(1, 4, figsize=(16, 4.5))
    panels = [
        (sample_image, "Original"),
        (ideal_img, f"Ideal LPF (D0={int(d0_values[0])}) — Ringing"),
        (butter_img, f"Butterworth (n=2, D0={int(d0_values[0])})"),
        (gauss_img, f"Gaussian (D0={int(d0_values[0])})"),
    ]
    for a, (im, title) in zip(ax2, panels):
        a.imshow(im, cmap="gray", vmin=0, vmax=255)
        a.set_title(title)
        a.axis("off")
    fig2.suptitle(
        "Ideal Low-Pass Ringing (Gibbs Phenomenon) vs Smooth Roll-Off", fontsize=12
    )
    plt.tight_layout()
    ringing_path = out_dir / "ideal_lowpass_ringing.png"
    fig2.savefig(ringing_path, dpi=180)
    plt.close(fig2)

    return cutoff_path, ringing_path


def evaluate_parallel(
    pool: ProcessPoolExecutor,
    selected_ids: list[str],
    config: dict,
    sp_level: float | None = None,
) -> EvaluationSummary:
    """Evaluate all selected_ids across a persistent ProcessPoolExecutor."""
    tasks = [(img_id, config, sp_level) for img_id in selected_ids]
    records: list[EvaluationRecord] = []
    total = len(tasks)
    for idx, rec in enumerate(pool.map(_eval_one, tasks, chunksize=32), start=1):
        records.append(rec)
        if idx % 750 == 0 or idx == total:
            print(f"  ... {config['name']}: {idx}/{total} images done", flush=True)
    return _build_summary(records)


def _run_and_log(
    pool: ProcessPoolExecutor,
    selected_ids: list[str],
    config: dict,
    *,
    author: str,
    date: str,
    output_root: Path,
    log_path: Path,
    stage_label: str,
    note_prefix: str,
    sp_level: float | None = None,
) -> None:
    name = str(config["name"])
    run_id = f"{date}-{name}"
    start = time.perf_counter()
    summary = evaluate_parallel(pool, selected_ids, config, sp_level=sp_level)
    elapsed = time.perf_counter() - start
    write_evaluation(output_root / run_id, summary)
    rows = summary_rows(
        summary, config, run_id=run_id, author=author, date=date, time_s=elapsed
    )
    for r in rows:
        r["stage"] = stage_label
        r["notes"] = f"{note_prefix}; {r['notes']}"
    append_log(log_path, rows)
    print(
        f"[{name}] IoU={summary.mean_iou:.4f}±{summary.std_iou:.4f} | "
        f"F1@0.3={summary.detection_at_0_3['f1']:.4f} | "
        f"CountErr={summary.mean_count_error:.2f} | {elapsed:.1f}s",
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run Cutoff Study, Ablation 2, and Ablation 3 on the full dev split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--annotation-dir", required=True)
    parser.add_argument("--ids-file", default="data/splits/dev.txt")
    parser.add_argument("--author", required=True)
    parser.add_argument("--output-root", default="experiments/runs")
    parser.add_argument("--figures-dir", default="experiments/figures")
    parser.add_argument("--log", default="experiments/experiment_log.csv")
    parser.add_argument("--sample-image", help="image path for cutoff/ringing figures")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    args = parser.parse_args(argv)

    if Path(args.ids_file).name != "dev.txt":
        parser.error("studies must run on data/splits/dev.txt only")

    ids = read_ids_file(args.ids_file)
    images = _index_directory(Path(args.image_dir), IMAGE_SUFFIXES, "image")
    annotations = _index_directory(Path(args.annotation_dir), {".xml"}, "annotation")
    selected_ids = _select_ids(set(images), set(annotations), ids)
    items = [
        (img_id, str(images[img_id]), str(annotations[img_id]))
        for img_id in selected_ids
    ]

    date = dt.date.today().isoformat()
    output_root = Path(args.output_root)
    log_path = Path(args.log)

    base_b = load_pipeline_config("configs/pipeline_b.yaml")
    base_c = load_pipeline_config("configs/pipeline_c.yaml")

    # 1. Visual cutoff & ringing figures
    sample_path = args.sample_image or str(images[selected_ids[0]])
    c_fig, r_fig = render_cutoff_figures(load_image(sample_path), args.figures_dir)
    print(f"Saved figures: {c_fig}, {r_fig}", flush=True)

    print(f"Starting worker pool ({args.workers} workers, {len(items)} images)...", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(items, frozenset(IN_SCOPE_CLASSES)),
    ) as pool:
        # 2. Cutoff study (SKIPPED - already completed)
        for cfg in []:
            _run_and_log(
                pool,
                selected_ids,
                cfg,
                author=args.author,
                date=date,
                output_root=output_root,
                log_path=log_path,
                stage_label="frequency",
                note_prefix="cutoff study",
            )

        # 3. Ablation 2 (SKIPPED - already completed)
        for cfg in []:
            _run_and_log(
                pool,
                selected_ids,
                cfg,
                author=args.author,
                date=date,
                output_root=output_root,
                log_path=log_path,
                stage_label="ablation2",
                note_prefix="ablation 2",
            )

        # 4. Ablation 3: mean vs median under salt-and-pepper noise inside Pipeline B
        print("=== Running Ablation 3 (full dev, salt & pepper noise) ===", flush=True)
        for level in SP_NOISE_LEVELS:
            for base_cfg in make_ablation3_configs(base_b):
                cfg = copy.deepcopy(base_cfg)
                cfg["name"] = f"{base_cfg['name']}_lvl_{str(level).replace('.', '_')}"
                cfg["noise"] = {"kind": "salt_pepper", "level": level}
                _run_and_log(
                    pool,
                    selected_ids,
                    cfg,
                    author=args.author,
                    date=date,
                    output_root=output_root,
                    log_path=log_path,
                    stage_label="ablation3",
                    note_prefix=f"ablation 3 salt_pepper={level}",
                    sp_level=level,
                )

    print("All Phase 4 studies complete and logged!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
