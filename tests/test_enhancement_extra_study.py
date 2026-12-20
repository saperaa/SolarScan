import numpy as np

from src import pipeline
from src.enhancement_extra_study import extra_configs, method_figure
from src.smoothing_flatten_study import reference_config


def test_extra_configs_change_one_step_and_run():
    ref = reference_config()
    pairs = extra_configs(ref)
    assert len(pairs) == 5
    names = [[op["op"] for op in config["enhancement"]] for _, config in pairs]
    assert names[0] == ["negative", "gaussian"]
    assert names[1] == ["log", "gaussian"]
    assert names[2] == ["contrast_stretch", "gaussian", "laplacian_sharpen"]
    assert names[3] == ["contrast_stretch", "gaussian", "gradient_sharpen"]
    assert names[4] == ["contrast_stretch", "median"]
    image = np.full((64, 64), 180, dtype=np.uint8)
    image[20:30, 20:30] = 30
    for _, config in pairs:
        result = pipeline.run(image, config)
        assert result.mask.dtype == bool


def test_method_figure_writes_png(tmp_path):
    rng = np.random.default_rng(0)
    out = tmp_path / "methods.png"
    method_figure(rng.integers(0, 256, (48, 48), dtype=np.uint8), out)
    assert out.exists()
