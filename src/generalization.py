"""Second-dataset check: the final pipeline, unchanged, on the ELPV dataset (bonus).

ELPV (Buerhop-Lutz et al., EU PVSEC 2018; images CC BY-NC-SA 4.0) has 2,624 EL cells of
300x300 pixels from other modules and another camera, each labelled with the probability
that it is defective (0, 1/3, 2/3 or 1), and no boxes. We therefore test the pipeline's
decision (defective if it reports any region) against the label (defective if the
probability is at least 0.5). No parameter is changed for this dataset.

    python -m src.generalization --elpv-dir <elpv-dataset>/src/elpv_dataset/data \
        --config configs/tuned/pipeline_a.yaml --out experiments/elpv_results.csv
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

from src import pipeline
from src.config import load_pipeline_config
from src.data import load_image


def read_labels(path: Path) -> list[tuple[str, float, str]]:
    """``(image path, defect probability, cell type)`` rows of ELPV's ``labels.csv``."""
    rows = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 3:
            rows.append((parts[0], float(parts[1]), parts[2]))
    return rows


def confusion(pairs: list[tuple[bool, bool]]) -> dict[str, float]:
    """Accuracy, precision, recall and F1 of predicted vs true ``defective`` flags."""
    tp = sum(p and t for p, t in pairs)
    fp = sum(p and not t for p, t in pairs)
    fn = sum(t and not p for p, t in pairs)
    tn = sum(not p and not t for p, t in pairs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"n": len(pairs), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "accuracy": (tp + tn) / len(pairs) if pairs else 0.0,
            "precision": precision, "recall": recall, "f1": f1}


def _predict(job: tuple[str, dict]) -> int:
    path, config = job
    return len(pipeline.run(load_image(path), config).boxes)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--elpv-dir", required=True, type=Path)
    parser.add_argument("--config", default="configs/tuned/pipeline_a.yaml", type=Path)
    parser.add_argument("--out", default="experiments/elpv_results.csv", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)

    labels = read_labels(args.elpv_dir / "labels.csv")
    config = load_pipeline_config(args.config)
    jobs = [(str(args.elpv_dir / name), config) for name, _, _ in labels]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        counts = list(pool.map(_predict, jobs, chunksize=32))

    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["image", "defect_probability", "type", "predicted_count"])
        for (name, prob, kind), count in zip(labels, counts):
            writer.writerow([name, prob, kind, count])

    groups = {"all": lambda p, k: True, "mono": lambda p, k: k == "mono",
              "poly": lambda p, k: k == "poly"}
    for label, keep in groups.items():
        pairs = [(c > 0, p >= 0.5) for (_, p, k), c in zip(labels, counts) if keep(p, k)]
        m = confusion(pairs)
        print(f"{label:<5} n={m['n']:5d} acc {m['accuracy']:.3f}  P {m['precision']:.3f}  "
              f"R {m['recall']:.3f}  F1 {m['f1']:.3f}  (tp {m['tp']}, fp {m['fp']}, "
              f"fn {m['fn']}, tn {m['tn']})")
    for prob in (0.0, 1 / 3, 2 / 3, 1.0):
        sel = [c > 0 for (_, p, _), c in zip(labels, counts) if abs(p - prob) < 0.01]
        print(f"label {prob:.2f}: {sum(sel)}/{len(sel)} flagged defective")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
