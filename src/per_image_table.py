"""Merge per-image test results of several methods into one compact table (spec 3.4).

    python -m src.per_image_table --run final=experiments/test_eval/pipeline_a \
        --run baseline2=experiments/test_eval/baseline_simple \
        --run baseline1=<dir> --out experiments/test_per_image.csv

One row per test image; for each method its box-union IoU, predicted count, absolute
count error and F1 at IoU 0.3, plus the ground-truth count and classes.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

csv.field_size_limit(1 << 28)  # baseline 1 lists thousands of boxes per image
COLUMNS = ("box_union_iou", "predicted_count", "count_error", "f1_0_3")


def merge(runs: dict[str, Path]) -> list[dict[str, str]]:
    """Rows keyed by image ID, one column group per run."""
    table: dict[str, dict[str, str]] = {}
    for label, run_dir in runs.items():
        with (run_dir / "per_image.csv").open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                out = table.setdefault(row["image_id"], {
                    "image_id": row["image_id"],
                    "ground_truth_count": row["ground_truth_count"],
                    "ground_truth_classes": row["ground_truth_classes"],
                })
                for col in COLUMNS:
                    value = row[col]
                    out[f"{label}_{col}"] = f"{float(value):.4f}" if "." in value else value
    return [table[k] for k in sorted(table)]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="append", required=True, help="LABEL=run_dir")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    runs = dict(item.split("=", 1) for item in args.run)
    rows = merge({k: Path(v) for k, v in runs.items()})
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out}: {len(rows)} images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
