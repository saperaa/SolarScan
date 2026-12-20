"""Failure categories and stage figure for the final pipeline on the test split (spec 3.6).

Reads the per-image CSV that ``src.evaluate`` wrote for the final pipeline on the locked
test split (no pipeline choice depends on it), puts every failed image (box-union IoU
below 0.3) into one category, lists the 20 worst images, and draws every intermediate
stage for one example of each category::

    python -m src.failure_report --per-image experiments/test_eval/pipeline_a/per_image.csv \
        --config configs/tuned/pipeline_a.yaml --image-dir <test JPEGImages>

Categories (first match wins):

* ``false_alarm``: the cell has no in-scope defect but the pipeline reports one.
* ``small_or_thin``: every ground-truth box covers less than ``area_limit`` of the image,
  so the area filter can never keep it.
* ``large_missed``: a box at or above the limit exists, but nothing is predicted.
* ``box_mismatch``: boxes are predicted but overlap the ground truth too little.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from src import pipeline  # noqa: E402
from src.config import load_pipeline_config  # noqa: E402
from src.data import load_image  # noqa: E402

FAIL_IOU = 0.3
CATEGORIES = ("small_or_thin", "large_missed", "box_mismatch", "false_alarm")


def categorise(row: dict, area_limit: float = 0.05, image_area: int = 1024 * 1024) -> str:
    """Failure category of one per-image row, or ``"ok"`` if IoU >= 0.3."""
    gt = json.loads(row["ground_truth_boxes"])
    pred = json.loads(row["predicted_boxes"])
    if float(row["box_union_iou"]) >= FAIL_IOU:
        return "ok"
    if not gt:
        return "false_alarm" if pred else "ok"
    fracs = [(x1 - x0 + 1) * (y1 - y0 + 1) / image_area for x0, y0, x1, y1 in gt]
    if pred:
        return "box_mismatch"
    if max(fracs) < area_limit:
        return "small_or_thin"
    return "large_missed"


def worst(rows: list[dict], n: int = 20) -> list[dict]:
    """The ``n`` lowest-IoU images; ties broken by more missed boxes."""
    return sorted(rows, key=lambda r: (float(r["box_union_iou"]), -int(r["fn_iou_0_3"]),
                                       r["image_id"]))[:n]


def stage_figure(examples: list[tuple[str, str]], image_dir: Path, rows: dict, config: dict,
                 out: Path) -> None:
    """One row per example: input, every stage, and final boxes against ground truth."""
    fig, axes = plt.subplots(len(examples), 5, figsize=(14, 2.9 * len(examples)),
                             squeeze=False)
    for row_axes, (category, image_id) in zip(axes, examples):
        image = load_image(image_dir / f"{image_id}.jpg")
        result = pipeline.run(image, config)
        panels = [("input", image), ("enhancement", result.stages["enhancement"]),
                  ("segmentation", result.stages["segmentation"]),
                  ("morphology", result.stages["morphology"]), ("boxes", image)]
        for ax, (name, panel) in zip(row_axes, panels):
            ax.imshow(panel, cmap="gray", vmin=0, vmax=255 if panel.dtype != bool else 1)
            ax.set_title(name if name != "input" else f"{category}: {image_id}", fontsize=9)
            ax.axis("off")
        for x0, y0, x1, y1 in json.loads(rows[image_id]["ground_truth_boxes"]):
            row_axes[4].add_patch(Rectangle((x0, y0), x1 - x0 + 1, y1 - y0 + 1, fill=False,
                                            edgecolor="lime", linewidth=1.2))
        for x0, y0, x1, y1 in result.boxes:
            row_axes[4].add_patch(Rectangle((x0, y0), x1 - x0 + 1, y1 - y0 + 1, fill=False,
                                            edgecolor="red", linewidth=1.5))
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-image", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--out-csv", default="experiments/test_failures.csv", type=Path)
    parser.add_argument("--figure", default="report/figures/test_failures.png", type=Path)
    args = parser.parse_args(argv)

    with args.per_image.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_id = {r["image_id"]: r for r in rows}
    areas = {r["image_id"]: load_image(args.image_dir / f"{r['image_id']}.jpg").size
             for r in rows}
    cats = {r["image_id"]: categorise(r, image_area=areas[r["image_id"]]) for r in rows}
    counts = Counter(c for c in cats.values() if c != "ok")
    worst20 = worst(rows)

    with args.out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["rank", "image_id", "box_union_iou", "category", "classes",
                         "ground_truth_count", "predicted_count"])
        for rank, r in enumerate(worst20, 1):
            writer.writerow([rank, r["image_id"], r["box_union_iou"], cats[r["image_id"]],
                             ";".join(json.loads(r["ground_truth_classes"])),
                             r["ground_truth_count"], r["predicted_count"]])

    examples = []
    for cat in CATEGORIES:
        pool = [r["image_id"] for r in worst20 if cats[r["image_id"]] == cat] or \
            [i for i, c in cats.items() if c == cat]
        if pool:
            examples.append((cat, sorted(pool)[0]))
    stage_figure(examples, args.image_dir, by_id, load_pipeline_config(args.config),
                 args.figure)
    failed = sum(counts.values())
    print(f"failed images (IoU < {FAIL_IOU}): {failed} of {len(rows)}")
    for cat in CATEGORIES:
        print(f"  {cat:<14} {counts[cat]:4d}")
    print("worst 20 categories:", dict(Counter(cats[r['image_id']] for r in worst20)))
    print("examples:", examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
