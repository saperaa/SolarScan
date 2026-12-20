"""Unit tests for src.frequency_studies."""

import numpy as np

from src.config import load_pipeline_config
from src.frequency_studies import (
    make_ablation2_configs,
    make_ablation3_configs,
    make_cutoff_configs,
    render_cutoff_figures,
)
from src.pipeline import run


def test_config_builders():
    base_b = load_pipeline_config("configs/pipeline_b.yaml")
    base_c = load_pipeline_config("configs/pipeline_c.yaml")

    cutoffs = make_cutoff_configs(base_b)
    assert len(cutoffs) == 6
    assert all("restoration" not in c and "frequency" in c for c in cutoffs)

    ab2 = make_ablation2_configs(base_b, base_c)
    assert len(ab2) == 4
    names2 = [c["name"] for c in ab2]
    assert "ablation2_pipeline_c_with_notch" in names2
    assert "ablation2_pipeline_c_without_notch" in names2

    ab3 = make_ablation3_configs(base_b)
    assert len(ab3) == 2
    assert ab3[0]["restoration"][0]["op"] == "median"
    assert ab3[1]["restoration"][0]["op"] == "arithmetic_mean"


def test_render_cutoff_figures_and_pipeline_smoke(tmp_path):
    rng = np.random.default_rng(0)
    img = rng.integers(40, 220, size=(64, 64), dtype=np.uint8)
    c_path, r_path = render_cutoff_figures(img, tmp_path)
    assert c_path.is_file()
    assert r_path.is_file()

    base_b = load_pipeline_config("configs/pipeline_b.yaml")
    cfg = make_cutoff_configs(base_b)[0]
    res = run(img, cfg)
    assert res.mask.shape == img.shape
    assert res.mask.dtype == np.bool_
