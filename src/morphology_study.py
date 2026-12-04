"""Compare square and disk openings on a seeded development-set sample.

Run from the repository root:

    python -m src.morphology_study --image-dir <trainval JPEGImages> \
        --annotation-dir <trainval Annotations> --author <github-username>

The study only accepts ``dev.txt``. It appends each configuration's evaluation metrics
to ``experiments/experiment_log.csv``; never pass test-set folders or IDs.
"""

import argparse
import copy
import datetime as dt
import time
import uuid
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.config import load_pipeline_config
from src.evaluate import evaluate_dataset, read_ids_file
from src.run_baselines import append_log, summary_rows

OPENING_SHAPES = ("square", "disk")
OPENING_SIZES = (3, 5, 7)
BASE_CONFIG = Path("configs/baseline_simple.yaml")


def select_dev_sample(
    ids: Sequence[str],
    sample_size: int,
    seed: int,
) -> list[str]:
    """Choose a reproducible, sorted sample without replacement from dev IDs."""
    if not ids:
        raise ValueError("dev IDs must not be empty")
    if (
        isinstance(sample_size, bool)
        or not isinstance(sample_size, int)
        or not 1 <= sample_size <= len(ids)
    ):
        raise ValueError("sample_size must be between 1 and the number of dev IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("dev IDs must be unique")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    chosen = np.random.default_rng(seed).choice(ids, size=sample_size, replace=False)
    return sorted(str(image_id) for image_id in chosen)


def run_study(
    image_dir: str | Path,
    annotation_dir: str | Path,
    dev_ids: Sequence[str],
    *,
    sample_size: int,
    seed: int,
    author: str,
    log_path: str | Path,
    config_path: str | Path = BASE_CONFIG,
) -> list[dict[str, str]]:
    """Evaluate the six opening configurations on one seeded dev sample."""
    if not isinstance(author, str) or not author.strip():
        raise ValueError("author must be a nonempty GitHub username")
    selected_ids = select_dev_sample(dev_ids, sample_size, seed)
    base_config = load_pipeline_config(config_path)
    if base_config.get("name") != "baseline_simple":
        raise ValueError("morphology study requires the baseline_simple configuration")

    date = dt.date.today().isoformat()
    all_rows = []
    for shape in OPENING_SHAPES:
        for size in OPENING_SIZES:
            config = copy.deepcopy(base_config)
            config["morphology"] = [{"op": "opening", "shape": shape, "size": size}]
            start = time.perf_counter()
            summary = evaluate_dataset(
                image_dir,
                annotation_dir,
                config,
                ids=selected_ids,
            )
            elapsed = time.perf_counter() - start
            run_id = (
                f"{date}-baseline_simple-opening-{shape}-{size}-"
                f"{uuid.uuid4().hex[:8]}"
            )
            rows = summary_rows(
                summary,
                config,
                run_id=run_id,
                author=author,
                date=date,
                time_s=elapsed,
            )
            for row in rows:
                row["stage"] = "morphology"
                row["method"] = "opening"
                row["seed"] = str(seed)
                row["notes"] = (
                    f"{len(selected_ids)}-image seeded sample from data/splits/dev.txt; "
                    f"seed={seed}; shape={shape}; size={size}; "
                    f"worst={summary.worst_image_id}"
                )
            append_log(log_path, rows)
            all_rows.extend(rows)
            print(
                f"opening {shape}/{size}: IoU {summary.mean_iou:.4f}, "
                f"F1@0.3 {summary.detection_at_0_3['f1']:.4f}, "
                f"{len(selected_ids)} dev images"
            )
    return all_rows


def main(argv: Sequence[str] | None = None) -> int:
    """Run the six opening configurations on a seeded dev subset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", required=True, help="trainval image folder")
    parser.add_argument("--annotation-dir", required=True, help="trainval XML folder")
    parser.add_argument("--ids-file", default="data/splits/dev.txt")
    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--author", required=True, help="your GitHub username")
    parser.add_argument("--log", default="experiments/experiment_log.csv")
    args = parser.parse_args(argv)

    if Path(args.ids_file).name != "dev.txt":
        parser.error("morphology studies use the dev split only (data/splits/dev.txt)")
    run_study(
        args.image_dir,
        args.annotation_dir,
        read_ids_file(args.ids_file),
        sample_size=args.sample_size,
        seed=args.seed,
        author=args.author,
        log_path=args.log,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
