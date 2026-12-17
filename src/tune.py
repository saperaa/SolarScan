"""Tune Pipelines A, B and C one factor at a time on the development split (Phase 4).

Coordinate descent: start from ``configs/pipeline_<x>.yaml``, try every value of the
first factor with the others fixed, keep the best, then move to the next factor. Each
candidate is evaluated on a fixed, seeded sample of dev IDs (``--sample-size``, default
600) so the search fits in under an hour on 2 CPU cores; the tuned configs are then
confirmed on the full dev set with ``--confirm``.

Selection rule (decided before running): the highest mean box-union IoU, the primary
metric. Candidates within ``IOU_TIE`` of the best IoU count as tied; among those the
highest F1 @ IoU 0.3 wins, then the lowest count error.

    python -m src.tune --pipelines a b c --image-dir <trainval JPEGImages> \\
        --annotation-dir <trainval Annotations> --author <github-username> --workers 2

Writes ``configs/tuned/pipeline_<x>.yaml`` and appends every candidate to
``experiments/experiment_log.csv`` (stage ``tuning``). Only ``dev.txt`` is accepted.
"""

import argparse
import copy
import datetime as dt
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from src.config import load_pipeline_config
from src.evaluate import EvaluationSummary, evaluate_dataset, read_ids_file
from src.run_baselines import append_log, summary_rows

DEV_IDS_NAME = "dev.txt"
IOU_TIE = 0.005

# (factor label, path into the config, values). A path is a tuple of keys / list
# indices; the value at that path is replaced. Every pixel value is for 1024-px cells.
FACTORS = {
    "a": [
        ("roi margin", ("segmentation", "roi_margin"), [10, 20, 40]),
        ("gaussian ksize", ("enhancement", 1, "ksize"), [3, 5, 7]),
        ("opening shape", ("morphology", 0, "shape"), ["square", "disk"]),
        ("opening size", ("morphology", 0, "size"), [3, 5, 7]),
        ("min_area", ("measurement", "min_area"), [20, 50, 100, 200]),
    ],
    "b": [
        ("roi margin", ("segmentation", "roi_margin"), [10, 20, 40]),
        ("median size", ("restoration", 0, "size"), [3, 5, 7]),
        ("adaptive C", ("segmentation", "c"), [5, 10, 20, 40]),
        ("adaptive block", ("segmentation", "block_size"), [51, 101, 201]),
        ("opening size", ("morphology", 0, "size"), [3, 5, 7]),
        ("min_area", ("measurement", "min_area"), [20, 50, 100, 200]),
    ],
    "c": [
        ("roi margin", ("segmentation", "roi_margin"), [10, 20, 40]),
        ("flatten ksize", ("enhancement", 0, "ksize"), [51, 101, 201]),
        ("adaptive C", ("segmentation", "c"), [5, 10, 20, 40]),
        ("adaptive block", ("segmentation", "block_size"), [51, 101, 201]),
        ("closing size", ("morphology", 0, "size"), [3, 5, 7]),
        ("min_area", ("measurement", "min_area"), [30, 60, 120, 240]),
    ],
}


def get_path(config: dict, path: Sequence) -> object:
    """Value at ``path`` inside a nested config."""
    node = config
    for key in path:
        node = node[key]
    return node


def set_path(config: dict, path: Sequence, value) -> dict:
    """Deep copy of ``config`` with the value at ``path`` replaced."""
    new = copy.deepcopy(config)
    node = new
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return new


def better(a: EvaluationSummary, b: EvaluationSummary) -> bool:
    """True if ``a`` beats ``b`` under the selection rule in the module docstring."""
    if abs(a.mean_iou - b.mean_iou) > IOU_TIE:
        return a.mean_iou > b.mean_iou
    fa, fb = a.detection_at_0_3["f1"], b.detection_at_0_3["f1"]
    if fa != fb:
        return fa > fb
    return a.mean_count_error < b.mean_count_error


def sample_dev(ids: Sequence[str], size: int | None, seed: int) -> list[str]:
    """Seeded sample of dev IDs, sorted; all IDs if ``size`` is None or too large."""
    if size is None or size >= len(ids):
        return list(ids)
    rng = np.random.default_rng(seed)
    return sorted(ids[i] for i in rng.choice(len(ids), size=size, replace=False))


def _evaluate(job: tuple) -> tuple:
    image_dir, annotation_dir, config, ids = job
    start = time.perf_counter()
    summary = evaluate_dataset(image_dir, annotation_dir, config, ids=ids)
    return summary, time.perf_counter() - start


def _log(summary, config, elapsed, *, author, log_path, stage, note) -> None:
    date = dt.date.today().isoformat()
    rows = summary_rows(summary, config, run_id=f"{date}-{config['name']}", author=author,
                        date=date, time_s=elapsed)
    for row in rows:
        row["stage"] = stage
        row["notes"] = f"{note}; {summary.image_count} dev images"
    append_log(log_path, rows)


def tune_pipeline(key: str, image_dir, annotation_dir, ids, *, author: str,
                  log_path, workers: int = 1, base_path=None,
                  factors=None) -> tuple[dict, list[str]]:
    """Coordinate-descent tuning of one pipeline. Returns the tuned config and a report.

    ``base_path`` starts from another config (default ``configs/pipeline_<key>.yaml``);
    ``factors`` replaces the factor list, e.g. to extend a range that ended at its edge.
    """
    base = load_pipeline_config(base_path or f"configs/pipeline_{key}.yaml")
    name = str(base["name"]).removesuffix("_tuned")
    best_config = base
    best = None
    report = []
    for label, path, values in factors or FACTORS[key]:
        current = get_path(best_config, path)
        candidates = [set_path(best_config, path, v) for v in values]
        for config, value in zip(candidates, values):
            slug = label.replace(" ", "_")
            config["name"] = f"{name}-tune-{slug}-{value}"
        jobs = [(str(image_dir), str(annotation_dir), c, list(ids)) for c in candidates]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_evaluate, jobs))
        else:
            results = [_evaluate(job) for job in jobs]
        line = [f"{label}:"]
        winner = None
        for config, value, (summary, elapsed) in zip(candidates, values, results):
            _log(summary, config, elapsed, author=author, log_path=log_path,
                 stage="tuning", note=f"{name} {label}={value} (sample)")
            line.append(f"{value} -> IoU {summary.mean_iou:.4f}, "
                        f"F1 {summary.detection_at_0_3['f1']:.4f}, "
                        f"CE {summary.mean_count_error:.1f}")
            if winner is None or better(summary, winner[1]):
                winner = (value, summary)
        best_config = set_path(best_config, path, winner[0])
        best = winner[1]
        line.append(f"=> keep {winner[0]} (was {current})")
        report.append(" | ".join(line))
        print(report[-1], flush=True)
    best_config["name"] = f"{name}_tuned"
    report.append(f"{name} tuned (sample): IoU {best.mean_iou:.4f}, "
                  f"F1 {best.detection_at_0_3['f1']:.4f}, CE {best.mean_count_error:.1f}")
    return best_config, report


def write_config(config: dict, path: str | Path, header: str) -> Path:
    """Save a tuned config as YAML with a comment header."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(config, sort_keys=False, default_flow_style=None)
    path.write_text(header + body, encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pipelines", nargs="+", default=["a", "b", "c"],
                        choices=sorted(FACTORS))
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--annotation-dir", required=True)
    parser.add_argument("--ids-file", default="data/splits/dev.txt")
    parser.add_argument("--sample-size", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--author", required=True)
    parser.add_argument("--log", default="experiments/experiment_log.csv")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out-dir", default="configs/tuned")
    parser.add_argument("--extend", metavar="LABEL=V1,V2",
                        help="re-tune one factor from the tuned config in --out-dir with "
                             "new values, e.g. min_area=200,400,800")
    parser.add_argument("--confirm", action="store_true",
                        help="evaluate the tuned configs in --out-dir on the full dev set")
    args = parser.parse_args(argv)
    if Path(args.ids_file).name != DEV_IDS_NAME:
        parser.error("tuning uses the dev split only (data/splits/dev.txt)")
    ids = read_ids_file(args.ids_file)

    if args.confirm:
        configs = [load_pipeline_config(Path(args.out_dir) / f"pipeline_{k}.yaml")
                   for k in args.pipelines]
        jobs = [(args.image_dir, args.annotation_dir, c, ids) for c in configs]
        with ProcessPoolExecutor(max_workers=max(args.workers, 1)) as pool:
            results = list(pool.map(_evaluate, jobs))
        for config, (summary, elapsed) in zip(configs, results):
            _log(summary, config, elapsed, author=args.author, log_path=args.log,
                 stage="full", note=f"tuned {config['name']}, full dev")
            print(f"{config['name']}: IoU {summary.mean_iou:.4f} ± {summary.std_iou:.4f}, "
                  f"F1 {summary.detection_at_0_3['f1']:.4f}, "
                  f"CE {summary.mean_count_error:.1f} ({elapsed:.0f} s)", flush=True)
        return 0

    sample = sample_dev(ids, args.sample_size, args.seed)
    for key in args.pipelines:
        base_path, factors, previous = None, None, ""
        if args.extend:
            label, _, raw = args.extend.partition("=")
            matches = [f for f in FACTORS[key] if f[0] == label]
            if not matches:
                parser.error(f"unknown factor {label!r} for pipeline {key}")
            values = [yaml.safe_load(v) for v in raw.split(",")]
            factors = [(label, matches[0][1], values)]
            base_path = Path(args.out_dir) / f"pipeline_{key}.yaml"
            previous = "".join(line for line in base_path.read_text(encoding="utf-8")
                               .splitlines(keepends=True) if line.startswith("#   "))
        config, report = tune_pipeline(key, args.image_dir, args.annotation_dir, sample,
                                       author=args.author, log_path=args.log,
                                       workers=args.workers, base_path=base_path,
                                       factors=factors)
        report = [line.removeprefix("#   ").rstrip("\n") for line in
                  previous.splitlines(keepends=True)][:-1] + report if previous else report
        header = (f"# Tuned on {len(sample)} seeded dev images (seed {args.seed}) with\n"
                  "# python -m src.tune; one factor at a time, selection rule in\n"
                  "# src/tune.py. Search log:\n"
                  + "".join(f"#   {line}\n" for line in report))
        print(write_config(config, Path(args.out_dir) / f"pipeline_{key}.yaml", header))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
