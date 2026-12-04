"""Tests for the dev-only structuring-element study."""

import csv

import cv2
import numpy as np
import pytest

from src.morphology_study import run_study, select_dev_sample


def test_select_dev_sample_is_seeded_sorted_and_sized():
    ids = [f"cell-{index:02d}" for index in range(10)]

    first = select_dev_sample(ids, sample_size=4, seed=7)

    assert first == select_dev_sample(ids, sample_size=4, seed=7)
    assert first == sorted(first)
    assert len(first) == len(set(first)) == 4


@pytest.mark.parametrize("sample_size", [0, -1, 11, True])
def test_select_dev_sample_rejects_invalid_size(sample_size):
    with pytest.raises(ValueError, match="sample_size"):
        select_dev_sample(["a", "b"], sample_size=sample_size, seed=0)


def test_select_dev_sample_rejects_negative_seed():
    with pytest.raises(ValueError, match="seed"):
        select_dev_sample(["a", "b"], sample_size=1, seed=-1)


def test_run_study_logs_all_six_configurations(tmp_path, capsys):
    image_dir = tmp_path / "images"
    annotation_dir = tmp_path / "annotations"
    image_dir.mkdir()
    annotation_dir.mkdir()
    for image_id in ("cell-a", "cell-b"):
        image = np.full((32, 32), 180, dtype=np.uint8)
        image[10:20, 10:20] = 40
        assert cv2.imwrite(str(image_dir / f"{image_id}.png"), image)
        (annotation_dir / f"{image_id}.xml").write_text(
            "<annotation><object><name>crack</name><bndbox>"
            "<xmin>11</xmin><ymin>11</ymin><xmax>20</xmax><ymax>20</ymax>"
            "</bndbox></object></annotation>",
            encoding="utf-8",
        )

    log_path = tmp_path / "experiment_log.csv"
    rows = run_study(
        image_dir,
        annotation_dir,
        ["cell-a", "cell-b"],
        sample_size=1,
        seed=3,
        author="tester",
        log_path=log_path,
    )

    with log_path.open(newline="", encoding="utf-8") as log_file:
        saved_rows = list(csv.DictReader(log_file))
    configurations = {
        (row["params"], row["run_id"])
        for row in saved_rows
        if row["metric_name"] == "box_union_iou_mean"
    }
    assert len(rows) == len(saved_rows) == 6 * 8
    assert len(configurations) == 6
    assert {row["stage"] for row in saved_rows} == {"morphology"}
    assert {row["method"] for row in saved_rows} == {"opening"}
    assert all("seed=3" in row["notes"] for row in saved_rows)
    assert "opening square/3" in capsys.readouterr().out
