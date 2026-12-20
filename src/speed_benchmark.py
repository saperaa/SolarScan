"""Speed optimization check (bonus): separable vs 2D Gaussian in the final pipeline.

Runs the final pipeline on dev images twice, once with the original 2D convolution for
the Gaussian step and once with the separable version now used by
``enhancement.gaussian_filter``, checks that every output (boxes and final mask) is
identical, and reports the time per image. Dev images only.

    python -m src.speed_benchmark --image-dir <trainval JPEGImages> --limit 300
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence
from unittest import mock

import numpy as np

from src import enhancement, pipeline
from src.config import load_pipeline_config
from src.data import load_image
from src.evaluate import read_ids_file


def gaussian_2d(img, ksize, sigma, border="reflect"):
    """The original 2D-kernel Gaussian filter, kept as the speed reference."""
    ax = np.arange(-(ksize // 2), ksize // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    result = enhancement.convolve2d(img, kernel, border)
    return np.clip(np.round(result), 0, 255).astype(np.uint8)


def _time_one(job: tuple[str, dict]) -> tuple[bool, float, float]:
    path, config = job
    image = load_image(path)
    start = time.perf_counter()
    fast = pipeline.run(image, config)
    t_fast = time.perf_counter() - start
    with mock.patch.object(enhancement, "gaussian_filter", gaussian_2d):
        start = time.perf_counter()
        slow = pipeline.run(image, config)
        t_slow = time.perf_counter() - start
    same = fast.boxes == slow.boxes and np.array_equal(fast.mask, slow.mask)
    return same, t_slow, t_fast


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--config", default="configs/tuned/pipeline_a.yaml", type=Path)
    parser.add_argument("--ids-file", default="data/splits/dev.txt")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", default="experiments/speed_benchmark.json", type=Path)
    args = parser.parse_args(argv)
    if Path(args.ids_file).name != "dev.txt":
        parser.error("the benchmark runs on dev images only")
    ids = read_ids_file(args.ids_file)[: args.limit]
    config = load_pipeline_config(args.config)
    jobs = [(str(args.image_dir / f"{i}.jpg"), config) for i in ids]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_time_one, jobs, chunksize=8))
    same = sum(r[0] for r in results)
    slow = float(np.mean([r[1] for r in results]))
    fast = float(np.mean([r[2] for r in results]))
    summary = {"images": len(results), "identical_outputs": same,
               "mean_time_2d_s": round(slow, 4), "mean_time_separable_s": round(fast, 4),
               "speedup": round(slow / fast, 2)}
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
