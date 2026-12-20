import numpy as np

from src.enhancement import gaussian_filter
from src.speed_benchmark import gaussian_2d


def test_reference_and_separable_gaussian_agree():
    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, (50, 60), dtype=np.uint8)
    for border in ("zero", "replicate", "reflect"):
        assert np.array_equal(gaussian_2d(image, 7, 1.0, border),
                              gaussian_filter(image, 7, 1.0, border))
