"""Tests for the noise main experiment and its one-shot test-set guard."""

import numpy as np
import pytest

from src.main_experiment import (NOISE_LEVELS, SEEDS, has_final_test_run, jobs_for,
                                 logged_runs, main, noisy_runner, run_suffix)
from src.run_baselines import LOG_COLUMNS, append_log

CONFIG = {"name": "tiny", "segmentation": {"method": "otsu", "dark_objects": True}}


def _cell():
    image = np.full((64, 64), 180, dtype=np.uint8)
    image[20:44, 30:33] = 40
    return image


def test_jobs_cover_clean_reference_and_every_level_and_seed():
    jobs = jobs_for("img", "ann", CONFIG, ["a"])

    pairs = [(job[4], job[5]) for job in jobs]

    assert pairs[0] == (0.0, 0)
    assert len(pairs) == 1 + len(NOISE_LEVELS) * len(SEEDS)
    assert len(set(pairs)) == len(pairs)


def test_noisy_runner_is_seeded_and_level_zero_is_clean():
    image = _cell()

    clean = noisy_runner(image, CONFIG, level=0, seed=5)
    first = noisy_runner(image, CONFIG, level=15, seed=1)
    again = noisy_runner(image, CONFIG, level=15, seed=1)

    assert clean.boxes == noisy_runner(image, CONFIG, level=0, seed=9).boxes
    assert np.array_equal(first.mask, again.mask)


def test_has_final_test_run_detects_a_previous_final_run(tmp_path):
    log = tmp_path / "log.csv"
    assert not has_final_test_run(log, "tiny")
    row = dict.fromkeys(LOG_COLUMNS, "x")
    row.update(pipeline="tiny", stage="final-test")
    append_log(log, [row])

    assert has_final_test_run(log, "tiny")
    assert not has_final_test_run(log, "other")


def test_test_split_needs_final_flag(tmp_path):
    with pytest.raises(SystemExit):
        main(["--config", "configs/pipeline_a.yaml", "--image-dir", str(tmp_path),
              "--annotation-dir", str(tmp_path), "--author", "me", "--split", "test"])


def _log_runs(log, pipeline, split, pairs):
    rows = []
    for level, seed in pairs:
        row = dict.fromkeys(LOG_COLUMNS, "x")
        row.update(pipeline=pipeline, stage="final-test",
                   run_id="2026-12-17-" + run_suffix(pipeline, split, level, seed))
        rows.append(row)
    append_log(log, rows)


def test_logged_runs_strips_the_date(tmp_path):
    log = tmp_path / "log.csv"
    _log_runs(log, "tiny", "test", [(0.0, 0), (5.0, 1)])

    assert logged_runs(log, "final-test") == {"tiny-test-sigma0-seed0",
                                              "tiny-test-sigma5-seed1"}
    assert logged_runs(log, "main-dev") == set()


def test_test_split_refuses_a_second_complete_run(tmp_path):
    log = tmp_path / "log.csv"
    pairs = [(job[4], job[5]) for job in jobs_for("i", "a", CONFIG, ["x"])]
    _log_runs(log, "pipeline_a", "test", pairs)

    with pytest.raises(SystemExit):
        main(["--config", "configs/pipeline_a.yaml", "--image-dir", str(tmp_path),
              "--annotation-dir", str(tmp_path), "--author", "me", "--split", "test",
              "--final", "--log", str(log)])
