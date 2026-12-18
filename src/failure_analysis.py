"""Failure analysis of a pipeline on the dev split: which defects it finds and misses.

Runs the pipeline on every dev image and matches each in-scope ground-truth box to the
predicted boxes (box IoU >= 0.3, the detection threshold). Reports recall per class and
per box-area bin, and draws the images with the lowest box-union IoU among those that
have ground truth. Dev only: the test set is never read here.

    python -m src.failure_analysis --config configs/tuned/pipeline_a.yaml \
        --image-dir <trainval JPEGImages> --annotation-dir <trainval Annotations>
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

from src import pipeline
from src.config import load_pipeline_config
from src.data import IN_SCOPE_CLASSES, load_annotations, load_image
from src.evaluate import read_ids_file
from src.metrics import _box_iou, box_union_iou

AREA_BINS = ((0, 0.01), (0.01, 0.05), (0.05, 0.2), (0.2, 1.01))
THRESHOLD = 0.3


def area_bin(box, shape) -> str:
    """Label of the bin holding the box's area as a fraction of the image."""
    x0, y0, x1, y1 = box
    frac = (x1 - x0 + 1) * (y1 - y0 + 1) / (shape[0] * shape[1])
    for low, high in AREA_BINS:
        if low <= frac < high:
            return f"{low * 100:g}-{min(high, 1) * 100:g}%"
    return "100%"


def analyse_image(job: tuple) -> dict:
    """Per-box hit/miss records and the box-union IoU for one image."""
    image_path, xml_path, config = job
    image = load_image(image_path)
    gt = [(name, box) for name, box in load_annotations(xml_path) if name in IN_SCOPE_CLASSES]
    pred = pipeline.run(image, config).boxes
    records = []
    for name, box in gt:
        hit = any(_box_iou(box, p) >= THRESHOLD for p in pred)
        records.append((name, area_bin(box, image.shape), hit))
    iou = box_union_iou(pred, [b for _, b in gt], image.shape)
    return {"id": Path(image_path).stem, "records": records, "iou": iou,
            "n_pred": len(pred), "n_gt": len(gt)}


def summarise(results: list[dict]) -> tuple[dict, dict]:
    """Recall per class and per area bin: {key: (found, total)}."""
    by_class: dict = defaultdict(lambda: [0, 0])
    by_area: dict = defaultdict(lambda: [0, 0])
    for res in results:
        for name, area, hit in res["records"]:
            by_class[name][0] += hit
            by_class[name][1] += 1
            by_area[area][0] += hit
            by_area[area][1] += 1
    return dict(by_class), dict(by_area)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--annotation-dir", required=True, type=Path)
    parser.add_argument("--ids-file", default="data/splits/dev.txt")
    parser.add_argument("--out", default="experiments/failure_analysis.csv", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if Path(args.ids_file).name != "dev.txt":
        parser.error("failure analysis runs on the dev split only")

    config = load_pipeline_config(args.config)
    ids = read_ids_file(args.ids_file)
    jobs = [(args.image_dir / f"{i}.jpg", args.annotation_dir / f"{i}.xml", config)
            for i in ids]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(analyse_image, jobs, chunksize=16))

    by_class, by_area = summarise(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["group", "key", "found", "total", "recall"])
        for group, table in (("class", by_class), ("area", by_area)):
            for key, (found, total) in sorted(table.items()):
                writer.writerow([group, key, found, total, f"{found / total:.3f}"])
    worst = sorted((r for r in results if r["n_gt"]), key=lambda r: (r["iou"], -r["n_gt"]))
    print("lowest-IoU images:", " ".join(r["id"] for r in worst[:10]))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
