"""PSNR-per-noise-type study for the restoration filters (Member 4).

Synthetic dry run (no data needed, results are NOT dev results):
    python -m src.psnr_study --out experiments/psnr_synthetic.csv

Real dev images (a fixed, seeded sample of the dev split):
    python -m src.psnr_study --image-dir <trainval JPEGImages> --sample 100 \
        --out experiments/psnr_dev.csv --log experiments/experiment_log.csv \
        --author <github-username>
"""
import argparse
import csv
import datetime
import json
import time
from pathlib import Path

import numpy as np
from skimage import data as skdata

from src import metrics, restoration
from src.data import add_noise, load_image
from src.evaluate import read_ids_file
from src.run_baselines import append_log

NOISES = {
    "gaussian": (10.0, 25.0),
    "salt_pepper": (0.05, 0.15),
    "speckle": (0.1, 0.3),
    "poisson": (30.0, 100.0),
}

FILTERS = {
    "none": lambda img: img,
    "arithmetic_mean": restoration.arithmetic_mean,
    "geometric_mean": restoration.geometric_mean,
    "harmonic_mean": restoration.harmonic_mean,
    "contraharmonic_q+1.5": lambda i: restoration.contraharmonic_mean(i, 3, 1.5),
    "contraharmonic_q-1.5": lambda i: restoration.contraharmonic_mean(i, 3, -1.5),
    "median": restoration.median_filter,
    "max": restoration.max_filter,
    "min": restoration.min_filter,
    "midpoint": restoration.midpoint_filter,
    "alpha_trimmed_d2": restoration.alpha_trimmed_mean,
}

DEV_IDS_NAME = "dev.txt"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

# PSNR is infinite when a filter returns the clean image exactly (MSE = 0).
# Per-image values are capped here before averaging so one such image cannot
# turn a whole mean into inf.
PSNR_CAP_DB = 100.0


def synthetic_images(size=128):
    """Return a dict of name -> uint8 (size, size) test images.

    'camera' is a crop of scikit-image's bundled photo. 'cell' imitates an
    EL cell: bright centre, darker edges and vertical busbar stripes.
    """
    camera = skdata.camera()[:size, :size].copy()
    y, x = np.mgrid[0:size, 0:size]
    radial = np.hypot(y - size / 2, x - size / 2) / (size / 2)
    cell = 200.0 - 80.0 * np.clip(radial, 0, 1) ** 2
    cell[:, size // 3::size // 3] -= 40.0
    return {"camera": camera, "cell": np.clip(cell, 0, 255).astype(np.uint8)}


def center_crop(img, size):
    """Return the central size x size crop of a uint8 (H, W) image.

    size <= 0 or larger than the image returns the image unchanged.
    """
    h, w = img.shape
    if size <= 0 or size >= min(h, w):
        return img
    top, left = (h - size) // 2, (w - size) // 2
    return img[top:top + size, left:left + size]


def load_dev_images(image_dir, ids_file, sample=100, seed=0, crop=0):
    """Load a fixed, seeded sample of the images listed in ids_file.

    image_dir: folder with one image per ID (stem = ID, any common suffix).
    ids_file: one image ID per line (for example data/splits/dev.txt).
    sample: number of IDs to draw without replacement (0 = all IDs). Only the
    drawn IDs need an image file, so a folder holding just the sample works.
    crop: optional central crop size in pixels (0 = full image).
    Returns a dict ID -> uint8 (H, W), loaded with src.data.load_image.
    Raises ValueError unless ids_file is named dev.txt, so the held-out test
    split (test.txt) cannot be used by mistake.
    """
    if Path(ids_file).name != DEV_IDS_NAME:
        raise ValueError(f"only the dev split ({DEV_IDS_NAME}) may be used, got {ids_file}")
    folder = Path(image_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"image directory does not exist: {folder}")
    paths = {p.stem: p for p in sorted(folder.iterdir())
             if p.suffix.lower() in IMAGE_SUFFIXES}
    ids = sorted(read_ids_file(ids_file))
    if 0 < sample < len(ids):
        pick = np.random.default_rng(seed).choice(len(ids), sample, replace=False)
        ids = [ids[i] for i in sorted(pick)]
    missing = [i for i in ids if i not in paths]
    if missing:
        raise FileNotFoundError(f"{len(missing)} IDs have no image, e.g. {missing[:3]}")
    return {i: center_crop(load_image(paths[i]), crop) for i in ids}


def drop_constant(images):
    """Split images into (kept, dropped_ids), dropping constant images.

    A constant image (for example all black) carries no structure: noise
    and filtering can return it unchanged, which makes PSNR infinite.
    images: dict name -> uint8 (H, W). Returns (dict, sorted list of IDs).
    """
    kept = {k: v for k, v in images.items() if v.max() > v.min()}
    return kept, sorted(set(images) - set(kept))


def run_study(images, seed=0):
    """Return a list of result dicts (image, noise, level, filter, mse, psnr).

    images: dict name -> clean uint8 (H, W) image. Noise is added with the
    fixed seed, then every filter in FILTERS is applied and compared with
    the clean image using metrics.mse and metrics.psnr.
    """
    rows = []
    for name, clean in images.items():
        for kind, levels in NOISES.items():
            for level in levels:
                noisy = add_noise(clean, kind, level, seed)
                for fname, fn in FILTERS.items():
                    out = fn(noisy)
                    rows.append({
                        "image": name, "noise": kind, "level": level,
                        "filter": fname, "seed": seed,
                        "mse": round(metrics.mse(out, clean), 4),
                        "psnr": round(metrics.psnr(out, clean), 4),
                    })
    return rows


def summarise(rows):
    """Average the per-image rows into one row per (noise, level, filter).

    Returns a list of dicts with n_images, mse_mean, psnr_mean and psnr_std
    (population std over images), in first-seen order. Per-image PSNR is
    capped at PSNR_CAP_DB (see above) before averaging.
    """
    groups = {}
    for row in rows:
        key = (row["noise"], row["level"], row["filter"])
        groups.setdefault(key, []).append(row)
    out = []
    for (noise, level, fname), items in groups.items():
        psnr = np.minimum([r["psnr"] for r in items], PSNR_CAP_DB)
        mse = np.array([r["mse"] for r in items])
        out.append({
            "noise": noise, "level": level, "filter": fname,
            "n_images": len(items), "mse_mean": round(float(mse.mean()), 4),
            "psnr_mean": round(float(psnr.mean()), 4),
            "psnr_std": round(float(psnr.std()), 4),
        })
    return out


def best_filters(rows):
    """Return {(noise, level): (filter, psnr_mean)} with the highest mean PSNR.

    rows: output of summarise (or any dicts with noise, level, filter, psnr_mean).
    """
    best = {}
    for row in rows:
        key = (row["noise"], row["level"])
        if key not in best or row["psnr_mean"] > best[key][1]:
            best[key] = (row["filter"], row["psnr_mean"])
    return best


def log_rows(summary, author, seed, time_s, notes):
    """Convert summary rows to experiment_log.csv rows (one per filter setting)."""
    today = datetime.date.today().isoformat()
    return [{
        "run_id": f"{today}-psnr_study", "date": today, "author": author,
        "pipeline": "psnr_study", "stage": "restoration", "method": row["filter"],
        "params": json.dumps({"noise": row["noise"], "level": row["level"],
                              "n_images": row["n_images"]}, sort_keys=True),
        "seed": seed, "time_s": round(time_s, 2), "metric_name": "psnr_mean",
        "metric_value_dev": row["psnr_mean"], "notes": notes,
    } for row in summary]


def write_csv(path, rows):
    """Write a list of dicts to a CSV file with a header row."""
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    """Run the study (synthetic or dev images), write a CSV, print the winners."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="summary CSV path")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-dir", help="folder of dev images (omit = synthetic)")
    parser.add_argument("--ids-file", default="data/splits/dev.txt")
    parser.add_argument("--sample", type=int, default=100, help="IDs to sample, 0 = all")
    parser.add_argument("--crop", type=int, default=0, help="centre crop, 0 = full image")
    parser.add_argument("--log", help="experiment_log.csv to append real-run rows to")
    parser.add_argument("--author", help="GitHub username for the log rows")
    args = parser.parse_args(argv)
    if args.log and not (args.image_dir and args.author):
        parser.error("--log needs --image-dir and --author; synthetic runs are not results")
    start = time.perf_counter()
    if args.image_dir:
        images = load_dev_images(args.image_dir, args.ids_file, args.sample,
                                 args.seed, args.crop)
    else:
        images = synthetic_images()
    images, dropped = drop_constant(images)
    if not images:
        parser.error("every selected image is constant; nothing to study")
    if dropped:
        print(f"dropped {len(dropped)} constant images: {dropped}")
    summary = summarise(run_study(images, args.seed))
    elapsed = time.perf_counter() - start
    write_csv(args.out, summary)
    if args.log:
        notes = (f"dev split sample, {len(images)} images used "
                 f"({len(dropped)} constant dropped), crop {args.crop or 'full'}; "
                 "one noise seed; PSNR capped at 100 dB per image")
        append_log(args.log, log_rows(summary, args.author, args.seed, elapsed, notes))
    for key, (fname, value) in best_filters(summary).items():
        print(key, "->", fname, value)


if __name__ == "__main__":
    main()
