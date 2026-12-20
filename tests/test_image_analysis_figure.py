import numpy as np

from src.image_analysis_figure import make_figure, quantize


def test_quantize_keeps_requested_levels():
    image = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert len(np.unique(quantize(image, 8))) == 8
    assert quantize(image, 256).tolist() == image.tolist()


def test_make_figure_writes_png(tmp_path):
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    out = tmp_path / "fig.png"
    make_figure(image, image, ("a", "b"), out)
    assert out.exists()
