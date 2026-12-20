"""Remaining spatial-enhancement methods of the brief: negative, log, Laplacian and gradient
sharpening, and median smoothing, on the same reference as the enhancement study.

Reference: Pipeline A without the cell mask (``configs/pipeline_a.yaml`` minus ``roi``),
as used by ``src.enhancement_study`` and ``src.smoothing_flatten_study``, so all results
compare directly. One change per run, full dev split, every run logged (stage
``enhancement``). ``--figure`` also draws every enhancement method on one dev image with
its histogram before and after.

    python -m src.enhancement_extra_study --image-dir <trainval JPEGImages> \
        --annotation-dir <trainval Annotations> --author <github-username> --workers 2
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import enhancement  # noqa: E402
from src.data import load_image  # noqa: E402
from src.evaluate import read_ids_file  # noqa: E402
from src.morphology_study import _run_configs, select_dev_sample  # noqa: E402
from src.smoothing_flatten_study import reference_config  # noqa: E402


def extra_configs(reference: dict) -> list[tuple[str, dict]]:
    """Five variants, each changing one enhancement step of the reference."""
    ops = reference["enhancement"]
    stretch = next(i for i, op in enumerate(ops) if op["op"] == "contrast_stretch")
    smooth = next(i for i, op in enumerate(ops) if op["op"] == "gaussian")
    variants = []

    def variant(label: str, name: str, edit) -> None:
        config = copy.deepcopy(reference)
        edit(config["enhancement"])
        config["name"] = f"pipeline_a_ref-enhancement-{name}"
        variants.append((label, config))

    variant("negative (replaces stretch)", "negative",
            lambda e: e.__setitem__(stretch, {"op": "negative"}))
    variant("log (replaces stretch)", "log", lambda e: e.__setitem__(stretch, {"op": "log"}))
    variant("Laplacian sharpen after smoothing", "laplacian_sharpen",
            lambda e: e.insert(smooth + 1, {"op": "laplacian_sharpen", "alpha": 1.0}))
    variant("gradient sharpen after smoothing", "gradient_sharpen",
            lambda e: e.insert(smooth + 1, {"op": "gradient_sharpen"}))
    variant("median 5x5 (replaces Gaussian)", "median5",
            lambda e: e.__setitem__(smooth, {"op": "median", "ksize": 5}))
    return variants


METHODS = (
    ("input", lambda img: img),
    ("negative", enhancement.negative),
    ("log", enhancement.log_transform),
    ("gamma 0.8", lambda img: enhancement.gamma_correction(img, 0.8)),
    ("contrast stretch", lambda img: enhancement.contrast_stretch(img, 1, 99)),
    ("hist. equalization", enhancement.histogram_equalization),
    ("mean 5", lambda img: enhancement.mean_filter(img, 5)),
    ("Gaussian 5", lambda img: enhancement.gaussian_filter(img, 5, 1.0)),
    ("median 5", lambda img: enhancement.median_smooth(img, 5)),
    ("Laplacian sharpen", lambda img: enhancement.laplacian_sharpen(img, 1.0)),
    ("gradient sharpen", enhancement.gradient_sharpen),
)


def method_figure(image, out: Path) -> None:
    """Every enhancement method on one image, each with its histogram."""
    fig, axes = plt.subplots(4, 6, figsize=(15, 9.5))
    cells = axes.reshape(-1, 2)  # 12 (image, histogram) pairs
    for (name, fn), (ax_img, ax_hist) in zip(METHODS, cells):
        result = fn(image)
        ax_img.imshow(result, cmap="gray", vmin=0, vmax=255)
        ax_img.set_title(name, fontsize=9)
        ax_img.axis("off")
        ax_hist.hist(result.ravel(), bins=64, range=(0, 256), color="0.3")
        ax_hist.set_yticks([])
        ax_hist.tick_params(labelsize=7)
    for ax in cells[len(METHODS):].ravel():
        ax.axis("off")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--annotation-dir", required=True, type=Path)
    parser.add_argument("--ids-file", default="data/splits/dev.txt")
    parser.add_argument("--sample-size", type=int, help="seeded dev sample (smoke test)")
    parser.add_argument("--author", required=True)
    parser.add_argument("--log", default="experiments/experiment_log.csv")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--figure", type=Path, help="also draw the method figure here")
    parser.add_argument("--figure-image", default="img000336")
    args = parser.parse_args(argv)
    if Path(args.ids_file).name != "dev.txt":
        parser.error("this study runs on the dev split only")
    if args.figure:
        method_figure(load_image(args.image_dir / f"{args.figure_image}.jpg"), args.figure)
    ids = read_ids_file(args.ids_file)
    scope = "full data/splits/dev.txt"
    if args.sample_size:
        ids = select_dev_sample(ids, args.sample_size, 0)
        scope = f"{args.sample_size}-image seeded sample (smoke test)"
    _run_configs(extra_configs(reference_config()), args.image_dir, args.annotation_dir,
                 ids, method="enhancement_extra",
                 note=f"negative/log/sharpening/median study; {scope}", seed=0,
                 author=args.author, log_path=args.log, runs_dir=None,
                 workers=args.workers, stage="enhancement")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
