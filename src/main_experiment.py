"""Main experiment: the final pipeline under noise, 3 levels x 3 seeds (Phase 5).

Every image gets seeded Gaussian noise (``src.data.add_noise``) before the pipeline
runs; the clean run (level 0) is included once as the reference. For each level the
three seeds are averaged and reported as mean ± std across seeds.

Development split (allowed any time):

    python -m src.main_experiment --config configs/tuned/pipeline_a.yaml \\
        --image-dir <trainval JPEGImages> --annotation-dir <trainval Annotations> \\
        --author <github-username> --workers 2

Test split: the single final run. It needs ``--split test --final`` and refuses to run
if the log already holds a test row for the same pipeline, so the test set is used once.
"""

import argparse
import csv
import datetime as dt
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from src.config import load_pipeline_config
from src.data import add_noise
from src.evaluate import evaluate_dataset, read_ids_file
from src.pipeline import run
from src.run_baselines import append_log, summary_rows

NOISE_KIND = "gaussian"
NOISE_LEVELS = (5.0, 15.0, 30.0)   # standard deviation in gray levels
SEEDS = (0, 1, 2)
SPLITS = {"dev": "data/splits/dev.txt", "test": "data/splits/test.txt"}


def noisy_runner(image: np.ndarray, config: dict, *, level: float, seed: int):
    """Run the pipeline on a seeded noisy copy of ``image``.

    The seed is mixed with a hash of the pixels so each image gets different noise,
    but the same image and seed always get the same noise.
    """
    if level == 0:
        return run(image, config)
    image_seed = (seed * 1_000_003 + int(image[::64, ::64].sum())) % (2**32)
    return run(add_noise(image, NOISE_KIND, level, image_seed), config)


def _evaluate(job: tuple) -> tuple:
    image_dir, annotation_dir, config, ids, level, seed = job
    start = time.perf_counter()
    runner = partial(noisy_runner, level=level, seed=seed)
    summary = evaluate_dataset(image_dir, annotation_dir, config, ids=ids,
                               pipeline_runner=runner)
    return level, seed, summary, time.perf_counter() - start


def jobs_for(image_dir, annotation_dir, config, ids) -> list[tuple]:
    """Clean reference once, then every noise level with every seed."""
    jobs = [(str(image_dir), str(annotation_dir), config, list(ids), 0.0, 0)]
    for level in NOISE_LEVELS:
        for seed in SEEDS:
            jobs.append((str(image_dir), str(annotation_dir), config, list(ids), level,
                         seed))
    return jobs


def has_final_test_run(log_path: str | Path, pipeline: str) -> bool:
    """True if the log already has a test-split row for ``pipeline``."""
    path = Path(log_path)
    if not path.exists():
        return False
    with path.open(newline="", encoding="utf-8") as fh:
        return any(row["pipeline"] == pipeline and row["stage"] == "final-test"
                   for row in csv.DictReader(fh))


def aggregate(results: list[tuple]) -> list[dict]:
    """Mean ± std across seeds per noise level for the three headline metrics."""
    table = []
    for level in sorted({r[0] for r in results}):
        rows = [r[2] for r in results if r[0] == level]
        values = {
            "iou": [s.mean_iou for s in rows],
            "f1": [s.detection_at_0_3["f1"] for s in rows],
            "count_error": [s.mean_count_error for s in rows],
        }
        entry = {"level": level, "seeds": len(rows)}
        for name, vals in values.items():
            entry[name] = (float(np.mean(vals)), float(np.std(vals)))
        table.append(entry)
    return table


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--annotation-dir", required=True)
    parser.add_argument("--split", choices=sorted(SPLITS), default="dev")
    parser.add_argument("--final", action="store_true",
                        help="required with --split test: this is the one final run")
    parser.add_argument("--author", required=True)
    parser.add_argument("--log", default="experiments/experiment_log.csv")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)

    config = load_pipeline_config(args.config)
    name = str(config.get("name", Path(args.config).stem))
    stage = "main-dev"
    if args.split == "test":
        if not args.final:
            parser.error("the test split needs --final: it is run exactly once")
        if has_final_test_run(args.log, name):
            parser.error(f"{name} already has a test-set run in {args.log}")
        stage = "final-test"
    ids = read_ids_file(SPLITS[args.split])

    jobs = jobs_for(args.image_dir, args.annotation_dir, config, ids)
    with ProcessPoolExecutor(max_workers=max(args.workers, 1)) as pool:
        results = list(pool.map(_evaluate, jobs))

    date = dt.date.today().isoformat()
    for level, seed, summary, elapsed in results:
        run_config = dict(config, seed=seed)
        run_id = f"{date}-{name}-{args.split}-sigma{level:g}-seed{seed}"
        rows = summary_rows(summary, run_config, run_id=run_id, author=args.author,
                            date=date, time_s=elapsed)
        for row in rows:
            row["stage"] = stage
            row["notes"] = (f"{args.split} split, {summary.image_count} images; "
                            f"{NOISE_KIND} noise sigma={level:g}, seed {seed}")
        append_log(args.log, rows)  # test values sit in metric_value_dev; stage says so

    print(f"{name} on {args.split} ({len(ids)} images), mean ± std across seeds:")
    for entry in aggregate(results):
        iou, f1, ce = entry["iou"], entry["f1"], entry["count_error"]
        print(f"  sigma {entry['level']:>4g}: IoU {iou[0]:.4f} ± {iou[1]:.4f}  "
              f"F1@0.3 {f1[0]:.4f} ± {f1[1]:.4f}  count error {ce[0]:.1f} ± {ce[1]:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
