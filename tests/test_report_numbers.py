import pytest

from src.report_numbers import build
from src.run_baselines import LOG_COLUMNS, append_log

METRICS = {"box_union_iou_mean": 0.2, "precision_iou0.3": 0.8, "recall_iou0.3": 0.1,
           "f1_iou0.3": 0.18, "count_error_mean": 1.5}


def _rows(run_id, stage, scale=1.0):
    rows = []
    for name, value in METRICS.items():
        row = dict.fromkeys(LOG_COLUMNS, "")
        row.update(run_id=run_id, stage=stage, metric_name=name,
                   metric_value_dev=f"{value * scale:.4f}")
        rows.append(row)
    return rows


def test_build_writes_every_macro(tmp_path):
    log = tmp_path / "log.csv"
    append_log(log, _rows("2026-11-26-baseline_simple", "full", 0.5))
    append_log(log, _rows("2026-12-17-pipeline_a_tuned", "full"))
    for seed in (0, 1, 2):
        append_log(log, _rows(f"2026-12-17-pipeline_a_tuned-test-sigma5-seed{seed}",
                              "final-test"))
    append_log(log, _rows("2026-12-17-pipeline_a_tuned-test-sigma0-seed0", "final-test"))

    tex = build(log)

    for macro in ("BaseTwoFone", "FinalDevFone", "FinalTestFone", "FinalTestIoU",
                  "DevRows", "NoiseText"):
        assert f"\\newcommand{{\\{macro}}}" in tex
    assert "\\newcommand{\\FinalTestFone}{0.180}" in tex
    assert "$\\sigma=5$" in tex


def test_build_needs_the_final_test_run(tmp_path):
    log = tmp_path / "log.csv"
    append_log(log, _rows("2026-11-26-baseline_simple", "full"))
    append_log(log, _rows("2026-12-17-pipeline_a_tuned", "full"))
    with pytest.raises(KeyError):
        build(log)
