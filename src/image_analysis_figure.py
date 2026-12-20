"""Image-analysis figure for the report (dev images only): histograms, illumination profile,
centred log-magnitude spectrum, and the resolution / gray-level reduction.

    python -m src.image_analysis_figure --image-dir <trainval JPEGImages> \
        --typical img000336 --difficult img000127 --out report/figures/image_analysis.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.data import downsample, load_image  # noqa: E402
from src.frequency import log_spectrum  # noqa: E402


def quantize(image: np.ndarray, levels: int) -> np.ndarray:
    """Reduce a uint8 image to ``levels`` evenly spaced gray levels."""
    step = 256 // levels
    return (image // step * step).astype(np.uint8)


def make_figure(typical: np.ndarray, difficult: np.ndarray, names: tuple[str, str],
                out: Path) -> None:
    fig = plt.figure(figsize=(12, 7.2))
    grid = fig.add_gridspec(3, 4, hspace=0.45, wspace=0.25)
    for col, (image, name) in enumerate(zip((typical, difficult), names)):
        ax = fig.add_subplot(grid[0, 2 * col])
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(name, fontsize=9)
        ax.axis("off")
        ax = fig.add_subplot(grid[0, 2 * col + 1])
        ax.hist(image.ravel(), bins=256, range=(0, 256), color="0.3")
        ax.set_title("histogram", fontsize=9)
        ax.set_yticks([])
    ax = fig.add_subplot(grid[1, 0:2])
    ax.plot(typical.mean(axis=1), color="0.2", linewidth=0.8)
    ax.set_title(f"{names[0]}: mean intensity by row (busbars dip)", fontsize=9)
    ax.set_xlabel("row", fontsize=8)
    ax = fig.add_subplot(grid[1, 2])
    ax.imshow(log_spectrum(typical), cmap="magma")
    ax.set_title("centred log spectrum", fontsize=9)
    ax.axis("off")
    ax = fig.add_subplot(grid[1, 3])
    ax.imshow(quantize(typical, 8), cmap="gray", vmin=0, vmax=255)
    ax.set_title("8 gray levels", fontsize=9)
    ax.axis("off")
    for col, factor in enumerate((1, 2, 4, 8)):
        ax = fig.add_subplot(grid[2, col])
        small = downsample(typical, factor)
        ax.imshow(small, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{small.shape[1]}×{small.shape[0]} px", fontsize=9)
        ax.axis("off")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--typical", default="img000336")
    parser.add_argument("--difficult", default="img000127")
    parser.add_argument("--out", default="report/figures/image_analysis.png", type=Path)
    args = parser.parse_args(argv)
    images = [load_image(args.image_dir / f"{i}.jpg") for i in (args.typical, args.difficult)]
    make_figure(images[0], images[1], (args.typical, args.difficult), args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
