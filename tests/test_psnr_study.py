import csv

import cv2
import numpy as np
import pytest

from src import psnr_study as p


def _ramp():
    return np.tile(np.arange(0, 64, dtype=np.uint8), (32, 1)) * 3


def test_run_study_row_count_and_ranges():
    rows = p.run_study({"ramp": _ramp()}, seed=0)
    n_levels = sum(len(v) for v in p.NOISES.values())
    assert len(rows) == n_levels * len(p.FILTERS)
    assert all(r["mse"] >= 0 and r["psnr"] > 0 for r in rows)


def test_run_study_is_reproducible():
    img = np.full((24, 24), 120, dtype=np.uint8)
    assert p.run_study({"flat": img}, 1) == p.run_study({"flat": img}, 1)


def test_median_beats_mean_on_salt_pepper():
    # Median removes impulses; the arithmetic mean only smears them.
    img = p.synthetic_images(64)["cell"]
    summary = p.summarise(p.run_study({"cell": img}, seed=0))
    psnr = {r["filter"]: r["psnr_mean"] for r in summary
            if r["noise"] == "salt_pepper" and r["level"] == 0.15}
    assert psnr["median"] > psnr["arithmetic_mean"]
    assert p.best_filters(summary)[("salt_pepper", 0.15)][1] == max(psnr.values())


def test_summarise_averages_over_images():
    rows = [
        {"noise": "gaussian", "level": 10.0, "filter": "median", "mse": 4.0, "psnr": 40.0},
        {"noise": "gaussian", "level": 10.0, "filter": "median", "mse": 8.0, "psnr": 30.0},
    ]
    out = p.summarise(rows)
    assert len(out) == 1
    assert out[0]["n_images"] == 2
    assert out[0]["psnr_mean"] == 35.0 and out[0]["psnr_std"] == 5.0
    assert out[0]["mse_mean"] == 6.0


def test_center_crop():
    img = np.arange(100, dtype=np.uint8).reshape(10, 10)
    out = p.center_crop(img, 4)
    assert out.shape == (4, 4) and out[0, 0] == img[3, 3]
    assert p.center_crop(img, 0) is img and p.center_crop(img, 50) is img


def _make_folder(tmp_path, n=6):
    folder = tmp_path / "imgs"
    folder.mkdir()
    rng = np.random.default_rng(0)
    for i in range(n):
        cv2.imwrite(str(folder / f"img{i:03d}.png"),
                    rng.integers(0, 256, (40, 48), dtype=np.uint8))
    ids = tmp_path / "dev.txt"
    ids.write_text("\n".join(f"img{i:03d}" for i in range(n)) + "\n")
    return folder, ids


def test_load_dev_images_sample_is_seeded_and_cropped(tmp_path):
    folder, ids = _make_folder(tmp_path)
    a = p.load_dev_images(folder, ids, sample=3, seed=0, crop=16)
    b = p.load_dev_images(folder, ids, sample=3, seed=0, crop=16)
    assert list(a) == list(b) and len(a) == 3
    assert all(v.shape == (16, 16) and v.dtype == np.uint8 for v in a.values())
    assert len(p.load_dev_images(folder, ids, sample=0)) == 6


def test_load_dev_images_missing_id_raises(tmp_path):
    folder, ids = _make_folder(tmp_path)
    ids.write_text(ids.read_text() + "img999\n")
    with pytest.raises(FileNotFoundError):
        p.load_dev_images(folder, ids, sample=0)


def test_main_real_run_writes_csv_and_log(tmp_path):
    folder, ids = _make_folder(tmp_path, n=4)
    out, log = tmp_path / "out.csv", tmp_path / "log.csv"
    p.main(["--out", str(out), "--image-dir", str(folder), "--ids-file", str(ids),
            "--sample", "2", "--crop", "16", "--log", str(log), "--author", "tester"])
    n_settings = sum(len(v) for v in p.NOISES.values()) * len(p.FILTERS)
    with open(out) as fh:
        assert len(list(csv.DictReader(fh))) == n_settings
    with open(log) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == n_settings
    assert rows[0]["author"] == "tester" and rows[0]["metric_name"] == "psnr_mean"
    assert "2 images" in rows[0]["notes"]


def test_log_requires_real_images(tmp_path):
    with pytest.raises(SystemExit):
        p.main(["--out", str(tmp_path / "o.csv"), "--log", str(tmp_path / "l.csv")])


def test_load_dev_images_only_needs_sampled_files(tmp_path):
    ids_all = [f"img{i:03d}" for i in range(50)]
    ids = tmp_path / "dev.txt"
    ids.write_text("\n".join(ids_all) + "\n")
    pick = np.random.default_rng(0).choice(50, 5, replace=False)
    folder = tmp_path / "imgs"
    folder.mkdir()
    for i in pick:
        cv2.imwrite(str(folder / f"{ids_all[i]}.png"), np.full((20, 20), 9, np.uint8))
    out = p.load_dev_images(folder, ids, sample=5, seed=0)
    assert sorted(out) == sorted(ids_all[i] for i in pick)


def test_summarise_caps_infinite_psnr():
    rows = [
        {"noise": "gaussian", "level": 10.0, "filter": "none", "mse": 0.0,
         "psnr": float("inf")},
        {"noise": "gaussian", "level": 10.0, "filter": "none", "mse": 4.0,
         "psnr": 40.0},
    ]
    out = p.summarise(rows)[0]
    assert out["psnr_mean"] == 70.0 and np.isfinite(out["psnr_std"])


def test_drop_constant_removes_flat_images():
    flat = np.zeros((8, 8), dtype=np.uint8)
    kept, dropped = p.drop_constant({"flat": flat, "ramp": _ramp()})
    assert list(kept) == ["ramp"] and dropped == ["flat"]


def test_main_survives_a_black_image(tmp_path):
    folder, ids = _make_folder(tmp_path, n=3)
    cv2.imwrite(str(folder / "img000.png"), np.zeros((40, 48), dtype=np.uint8))
    out, log = tmp_path / "out.csv", tmp_path / "log.csv"
    p.main(["--out", str(out), "--image-dir", str(folder), "--ids-file", str(ids),
            "--sample", "0", "--crop", "16", "--log", str(log), "--author", "t"])
    with open(log) as fh:
        rows = list(csv.DictReader(fh))
    assert all(np.isfinite(float(r["metric_value_dev"])) for r in rows)
    assert "1 constant dropped" in rows[0]["notes"]


def test_refuses_ids_file_other_than_dev(tmp_path):
    folder, ids = _make_folder(tmp_path)
    test_ids = tmp_path / "test.txt"
    test_ids.write_text(ids.read_text())
    with pytest.raises(ValueError):
        p.load_dev_images(folder, test_ids, sample=0)
    with pytest.raises(ValueError):
        p.main(["--out", str(tmp_path / "o.csv"), "--image-dir", str(folder),
                "--ids-file", str(test_ids)])
