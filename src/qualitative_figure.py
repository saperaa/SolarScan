"""Qualitative figure: predicted boxes against ground truth on chosen images.

Draws each image with its in-scope ground-truth boxes (green) and the boxes a
pipeline predicts (red), titled with the image ID and its box-union IoU.

Usage::

    python -m src.qualitative_figure --config configs/tuned/pipeline_a.yaml \
        --image-dir <JPEGImages> --annotation-dir <Annotations> \
        --ids img000383 img001934 --out report/figures/qualitative_final.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from src import pipeline  # noqa: E402
from src.config import load_pipeline_config  # noqa: E402
from src.data import IN_SCOPE_CLASSES, load_annotations, load_image  # noqa: E402
from src.metrics import box_union_iou  # noqa: E402


def _draw_boxes(ax, boxes, color: str) -> None:
    for x0, y0, x1, y1 in boxes:
        ax.add_patch(Rectangle((x0, y0), x1 - x0 + 1, y1 - y0 + 1,
                               fill=False, edgecolor=color, linewidth=1.5))


def make_figure(config: dict, image_dir: Path, annotation_dir: Path,
                ids: Sequence[str], out: Path) -> list[float]:
    """Render the figure and return the box-union IoU of each image."""
    fig, axes = plt.subplots(1, len(ids), figsize=(3.2 * len(ids), 3.6))
    if len(ids) == 1:
        axes = [axes]
    ious = []
    for ax, image_id in zip(axes, ids):
        image = load_image(image_dir / f"{image_id}.jpg")
        gt = [box for name, box in load_annotations(annotation_dir / f"{image_id}.xml")
              if name in IN_SCOPE_CLASSES]
        result = pipeline.run(image, config)
        iou = box_union_iou(result.boxes, gt, image.shape)
        ious.append(iou)
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        _draw_boxes(ax, gt, "lime")
        _draw_boxes(ax, result.boxes, "red")
        ax.set_title(f"{image_id}  IoU {iou:.2f}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Ground truth (green) vs prediction (red)", fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return ious


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--annotation-dir", required=True, type=Path)
    parser.add_argument("--ids", required=True, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    ious = make_figure(load_pipeline_config(args.config), args.image_dir,
                       args.annotation_dir, args.ids, args.out)
    for image_id, iou in zip(args.ids, ious):
        print(f"{image_id}: IoU {iou:.3f}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
