"""Tests for one-factor-at-a-time pipeline tuning."""

from types import SimpleNamespace

import pytest

from src.config import load_pipeline_config
from src.tune import (FACTORS, better, get_path, main, sample_dev, set_path,
                      write_config)


def _summary(iou, f1, count_error):
    return SimpleNamespace(mean_iou=iou, detection_at_0_3={"f1": f1},
                           mean_count_error=count_error)


@pytest.mark.parametrize("key", sorted(FACTORS))
def test_every_factor_path_exists_in_its_config(key):
    config = load_pipeline_config(f"configs/pipeline_{key}.yaml")

    for _, path, values in FACTORS[key]:
        current = get_path(config, path)
        assert current in values, f"{path}: start value {current} not among {values}"


def test_set_path_copies_and_leaves_the_original():
    config = {"morphology": [{"op": "opening", "size": 3}]}

    new = set_path(config, ("morphology", 0, "size"), 7)

    assert new["morphology"][0]["size"] == 7
    assert config["morphology"][0]["size"] == 3


def test_better_uses_iou_then_f1_then_count_error():
    assert better(_summary(0.30, 0.01, 90), _summary(0.27, 0.05, 10))
    assert better(_summary(0.270, 0.02, 90), _summary(0.272, 0.01, 10))  # IoU tie
    assert better(_summary(0.27, 0.02, 40), _summary(0.27, 0.02, 50))
    assert not better(_summary(0.27, 0.02, 50), _summary(0.27, 0.02, 40))


def test_sample_dev_is_seeded_sorted_and_capped():
    ids = [f"img{i:04d}" for i in range(100)]

    first = sample_dev(ids, 10, seed=0)

    assert first == sample_dev(ids, 10, seed=0) == sorted(first)
    assert len(set(first)) == 10
    assert sample_dev(ids, None, seed=0) == ids
    assert sample_dev(ids, 500, seed=0) == ids


def test_write_config_round_trips(tmp_path):
    config = load_pipeline_config("configs/pipeline_c.yaml")

    path = write_config(config, tmp_path / "c.yaml", "# header\n")

    assert path.read_text(encoding="utf-8").startswith("# header\n")
    assert load_pipeline_config(path) == config


def test_main_refuses_the_test_split(tmp_path):
    with pytest.raises(SystemExit):
        main(["--image-dir", str(tmp_path), "--annotation-dir", str(tmp_path),
              "--author", "me", "--ids-file", "data/splits/test.txt"])
