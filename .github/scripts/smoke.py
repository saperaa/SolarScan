"""End-to-end smoke test run by CI: every config through the real entry points.

Run from the repository root:  python .github/scripts/smoke.py [--out DIR]

Draws a synthetic 1024 x 1024 EL-like cell (busbars, fingers, a dark corner, one crack),
then for every YAML in ``configs/``:

* runs ``python -m src.run_pipeline`` as a subprocess, as a user would, and checks the
  exit code, the JSON it prints and the stage images it saves;
* builds the Gradio demo (``app.app.create_app``) with that config and calls its
  callback on the image and a matching annotation, without launching a server.

This proves the command-line tool and the demo run for every config; it says nothing
about detection quality (the synthetic image is not dev data).
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ANNOTATION = (
    "<annotation><object><name>crack</name><bndbox><xmin>598</xmin><ymin>298</ymin>"
    "<xmax>902</xmax><ymax>422</ymax></bndbox></object></annotation>"
)


def synthetic_cell(path: Path) -> None:
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:1024, :1024]
    image = 160 + 30 * np.exp(-((xx - 512) ** 2 + (yy - 512) ** 2) / (2 * 450 ** 2))
    image[:, [256, 512, 768]] = 70
    image[::40, :] -= 15
    corner = np.clip(1 - np.hypot(xx[:180, :180], yy[:180, :180]) / 250, 0, 1)
    image[:180, :180] -= 60 * corner
    cv2.line(image, (600, 300), (900, 420), 45, 3)
    image = np.clip(image + rng.normal(0, 6, image.shape), 0, 255).astype(np.uint8)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"could not write {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", help="keep outputs here (default: a temp folder)")
    args = parser.parse_args(argv)

    from app.app import create_app  # imported here so --help works without gradio

    work = Path(args.out or tempfile.mkdtemp(prefix="solarscan-smoke-"))
    work.mkdir(parents=True, exist_ok=True)
    image_path, annotation_path = work / "cell.png", work / "cell.xml"
    synthetic_cell(image_path)
    annotation_path.write_text(ANNOTATION, encoding="utf-8")

    configs = sorted(Path("configs").rglob("*.yaml"))
    if not configs:
        print("no configs found under configs/")
        return 1
    failures = 0
    for config in configs:
        out_dir = work / config.with_suffix("").as_posix().replace("/", "_")
        try:
            run = subprocess.run(
                [sys.executable, "-m", "src.run_pipeline", "--image", str(image_path),
                 "--config", str(config), "--output-dir", str(out_dir)],
                capture_output=True, text=True, timeout=300, check=True,
            )
            result = json.loads(run.stdout[run.stdout.index("{"):])
            assert result["decision"] in {"defective", "ok"}, result["decision"]
            assert result["count"] == len(result["boxes"])
            saved = {p.name for p in out_dir.rglob("*.png")}
            assert {"input.png", "final_mask.png", "boxes.png"} <= saved, saved

            summary, gallery, predicted, truth = create_app(config).fn(
                str(image_path), str(annotation_path))
            assert summary["count"] == result["count"], (summary["count"], result["count"])
            assert 0.0 <= summary["box_union_iou"] <= 1.0
            assert len(gallery) >= 3 and predicted.shape == truth.shape == (1024, 1024, 3)
        except (subprocess.SubprocessError, ValueError, KeyError, AssertionError) as exc:
            failures += 1
            detail = getattr(exc, "stderr", "") or repr(exc)
            print(f"FAIL  {config}: {detail.strip()[-2000:]}")
            continue
        print(f"ok    {config}: {result['decision']}, {result['count']} boxes, "
              f"IoU {summary['box_union_iou']:.3f}")
    print(f"{len(configs) - failures}/{len(configs)} configs passed; outputs in {work}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
