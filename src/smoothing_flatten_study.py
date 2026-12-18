"""Reproduce Yousef's kernel-size study and background-flattening ablation (Phase 4).

Both studies change one stage of the *reference* Pipeline A, i.e. ``configs/pipeline_a.yaml``
without the cell-region mask, which is the pipeline Yousef ran on 17 Dec 2026 (results in
``experiments/final_kernel_size_study/`` and ``experiments/final_ablation_study/``):

* ``kernel``: the Gaussian 5x5 smoothing replaced by a mean or Gaussian filter of size
  3, 5 or 7 (Gaussian sigma stays 1.0).
* ``flatten``: background flattening (kernel 31) inserted after contrast stretching,
  against the unchanged reference.

Full dev set only for results; ``--sample-size`` is a smoke test::

    python -m src.smoothing_flatten_study --study all --image-dir <trainval JPEGImages> \\
        --annotation-dir <trainval Annotations> --author <github-username> --workers 2
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import Sequence
from pathlib import Path

from src.config import load_pipeline_config
from src.evaluate import read_ids_file
from src.morphology_study import _run_configs, select_dev_sample

REFERENCE = Path("configs/pipeline_a.yaml")
KERNEL_SIZES = (3, 5, 7)
FLATTEN_KSIZE = 31
STUDIES = ("kernel", "flatten")


def reference_config(path: str | Path = REFERENCE) -> dict:
    """Pipeline A as Yousef ran it: the cell-region mask removed."""
    config = load_pipeline_config(path)
    config["segmentation"].pop("roi", None)
    config["segmentation"].pop("roi_margin", None)
    return config


def _smoothing_index(ops: list[dict]) -> int:
    for i, op in enumerate(ops):
        if op.get("op") == "gaussian":
            return i
    raise ValueError("reference config has no gaussian smoothing step")


def kernel_configs(reference: dict) -> list[tuple[str, dict]]:
    """Six variants: mean and Gaussian smoothing at 3, 5 and 7 px."""
    index = _smoothing_index(reference["enhancement"])
    sigma = reference["enhancement"][index].get("sigma", 1.0)
    pairs = []
    for kind in ("mean", "gaussian"):
        for size in KERNEL_SIZES:
            config = copy.deepcopy(reference)
            op = {"op": "mean", "ksize": size} if kind == "mean" else \
                {"op": "gaussian", "ksize": size, "sigma": sigma}
            config["enhancement"][index] = op
            config["name"] = f"pipeline_a_ref-kernel-{kind}{size}"
            pairs.append((f"{kind} {size}x{size}", config))
    return pairs


def flatten_configs(reference: dict, ksize: int = FLATTEN_KSIZE) -> list[tuple[str, dict]]:
    """The reference and the reference with background flattening after contrast stretch."""
    base = copy.deepcopy(reference)
    base["name"] = "pipeline_a_ref-flatten-without"
    flat = copy.deepcopy(reference)
    ops = flat["enhancement"]
    after = next((i + 1 for i, op in enumerate(ops) if op.get("op") == "contrast_stretch"), 0)
    ops.insert(after, {"op": "flatten_background", "ksize": ksize})
    flat["name"] = "pipeline_a_ref-flatten-with"
    return [("without flattening", base), (f"flattening k={ksize}", flat)]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", default="all", help="kernel, flatten or all")
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--annotation-dir", required=True)
    parser.add_argument("--ids-file", default="data/splits/dev.txt")
    parser.add_argument("--sample-size", type=int, help="seeded dev sample (smoke test only)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--author", required=True)
    parser.add_argument("--log", default="experiments/experiment_log.csv")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if Path(args.ids_file).name != "dev.txt":
        parser.error("this study runs on the dev split only")
    studies = list(STUDIES) if args.study == "all" else [args.study]
    if any(s not in STUDIES for s in studies):
        parser.error(f"unknown study {args.study!r}")

    ids = read_ids_file(args.ids_file)
    scope = "full data/splits/dev.txt"
    if args.sample_size:
        ids = select_dev_sample(ids, args.sample_size, args.seed)
        scope = f"{args.sample_size}-image seeded sample (smoke test)"
    reference = reference_config()
    common = dict(seed=args.seed, author=args.author, log_path=args.log, runs_dir=None,
                  workers=args.workers, stage="enhancement")
    if "kernel" in studies:
        _run_configs(kernel_configs(reference), args.image_dir, args.annotation_dir, ids,
                     method="smoothing_kernel",
                     note=f"kernel-size study (reproduces Yousef's); {scope}", **common)
    if "flatten" in studies:
        _run_configs(flatten_configs(reference), args.image_dir, args.annotation_dir, ids,
                     method="flatten_ablation",
                     note=f"flattening ablation (reproduces Yousef's); {scope}", **common)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
