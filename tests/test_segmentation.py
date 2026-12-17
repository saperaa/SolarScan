"""Tests for src/segmentation.py (owner: Mohamed Alaa, role 5)."""

import cv2
import numpy as np
import pytest
from skimage.filters import threshold_otsu

from src.segmentation import (
    adaptive_threshold,
    busbar_mask,
    correlate2d,
    edge_mask,
    hough_lines,
    laplacian,
    line_response,
    log_filter,
    otsu_threshold,
    prewitt_magnitude,
    roberts_magnitude,
    sobel_gradients,
    sobel_magnitude,
    threshold_mask,
    zero_crossings,
)


def test_otsu_hand_worked_4x4():
    # 4x4 image: eight pixels at 20 and eight at 200 (two clean classes).
    # For any k in [20, 199]: w0 = w1 = 0.5, mu0 = 20, mu1 = 200,
    #   sigma_B^2 = 0.5 * 0.5 * (20 - 200)^2 = 8100 (the maximum).
    # The first k reaching the maximum is 20, so Otsu returns 20:
    # every 20 is dark (<= 20), every 200 is bright.
    img = np.array(
        [[20, 20, 200, 200],
         [20, 20, 200, 200],
         [20, 20, 200, 200],
         [20, 20, 200, 200]],
        dtype=np.uint8,
    )
    t = otsu_threshold(img)
    assert t == 20
    mask = threshold_mask(img, t)
    assert mask[:, :2].all() and not mask[:, 2:].any()


def test_otsu_hand_worked_three_levels():
    # Values 10 (x4), 50 (x8), 240 (x4); 16 pixels, mean = 87.5.
    # k in [10, 49]: w0 = 4/16, mu0 = 10; w1 = 12/16, mu1 = (400 + 960) / 12 = 113.33
    #   sigma_B^2 = 0.25 * 0.75 * 103.33^2 = 2002.1
    # k in [50, 239]: w0 = 12/16, mu0 = 36.67; w1 = 4/16, mu1 = 240
    #   sigma_B^2 = 0.75 * 0.25 * 203.33^2 = 7752.1  -> larger, so k = 50
    img = np.array([10] * 4 + [50] * 8 + [240] * 4, dtype=np.uint8).reshape(4, 4)
    assert otsu_threshold(img) == 50


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_otsu_matches_skimage_and_opencv(seed):
    rng = np.random.default_rng(seed)
    dark = rng.normal(60, 15, 400)
    bright = rng.normal(170, 20, 1200)
    img = np.clip(np.concatenate([dark, bright]), 0, 255).astype(np.uint8).reshape(40, 40)

    t = otsu_threshold(img)
    assert t == int(threshold_otsu(img))
    t_cv, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    assert t == int(t_cv)


def test_otsu_constant_image():
    assert otsu_threshold(np.full((5, 5), 90, dtype=np.uint8)) == 90


def test_threshold_mask_dark_and_bright():
    img = np.array([[10, 127, 128, 255]], dtype=np.uint8)
    np.testing.assert_array_equal(threshold_mask(img, 127), [[True, True, False, False]])
    np.testing.assert_array_equal(
        threshold_mask(img, 127, dark_objects=False), [[False, False, True, True]]
    )
    assert threshold_mask(img, 127).dtype == bool


def test_adaptive_hand_worked_3x3():
    # Centre pixel 10 surrounded by 100s. 3x3 mean = (8 * 100 + 10) / 9 = 90.
    # With c = 5 the local threshold is 85: 10 <= 85 -> dark (True).
    # Every other pixel is 100 and its 3x3 window (replicate border) holds at most the
    # one 10, so its mean is >= 90 and 100 > 90 - 5 -> not dark (False).
    img = np.full((3, 3), 100, dtype=np.uint8)
    img[1, 1] = 10
    mask = adaptive_threshold(img, block_size=3, c=5)
    expected = np.zeros((3, 3), dtype=bool)
    expected[1, 1] = True
    np.testing.assert_array_equal(mask, expected)


@pytest.mark.parametrize(("block_size", "c"), [(3, 0), (11, 5), (31, 2), (51, -3)])
def test_adaptive_matches_opencv(block_size, c):
    rng = np.random.default_rng(block_size)
    y, x = np.mgrid[0:64, 0:80]
    base = 80 + 1.5 * x + rng.normal(0, 12, (64, 80))   # uneven brightness + noise
    img = np.clip(base, 0, 255).astype(np.uint8)

    expected = cv2.adaptiveThreshold(
        img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block_size, c
    )
    np.testing.assert_array_equal(adaptive_threshold(img, block_size, c), expected == 255)


def test_adaptive_finds_dark_line_under_uneven_light():
    # A global threshold fails on a brightness ramp; the adaptive one still finds the line.
    y, x = np.mgrid[0:40, 0:40]
    img = (60 + 4 * x).clip(0, 255).astype(np.uint8)
    img[20, :] = (img[20, :].astype(int) - 40).clip(0, 255).astype(np.uint8)
    mask = adaptive_threshold(img, block_size=9, c=10)
    assert mask[20, 2:-2].all()
    assert not mask[5, :].any()


@pytest.mark.parametrize("bad", [np.zeros((3, 3), np.float64), np.zeros((2, 2, 3), np.uint8)])
def test_rejects_bad_images(bad):
    with pytest.raises(ValueError):
        otsu_threshold(bad)


def test_adaptive_rejects_even_block():
    with pytest.raises(ValueError):
        adaptive_threshold(np.zeros((5, 5), np.uint8), 4, 0)


# --- Phase 3: edges, lines, busbars -----------------------------------------------------

BORDERS = [
    ("reflect", cv2.BORDER_REFLECT_101),
    ("replicate", cv2.BORDER_REPLICATE),
    ("zero", cv2.BORDER_CONSTANT),
]


def test_sobel_hand_worked_vertical_edge():
    # 3x3 image, right column bright:   0 0 100 / 0 0 100 / 0 0 100
    # Gx at the centre = (-1*0 + 1*100) + (-2*0 + 2*100) + (-1*0 + 1*100) = 400
    # Gy at the centre = 0 (every row is the same), so magnitude = 400.
    img = np.tile(np.array([0, 0, 100], dtype=np.uint8), (3, 1))
    gx, gy = sobel_gradients(img, "replicate")
    assert gx[1, 1] == 400 and gy[1, 1] == 0
    assert sobel_magnitude(img, "replicate")[1, 1] == pytest.approx(400.0)


def test_sobel_hand_worked_diagonal():
    # Single bright pixel 90 at the top-left of a 3x3 zero image, zero border.
    # Centre: Gx = -1*90 = -90, Gy = -1*90 = -90 -> magnitude = 90 * sqrt(2) = 127.28
    img = np.zeros((3, 3), dtype=np.uint8)
    img[0, 0] = 90
    assert sobel_magnitude(img, "zero")[1, 1] == pytest.approx(90 * np.sqrt(2))


@pytest.mark.parametrize(("border", "cv_border"), BORDERS)
def test_sobel_matches_opencv(border, cv_border):
    img = np.random.default_rng(3).integers(0, 256, (37, 52), dtype=np.uint8)
    gx, gy = sobel_gradients(img, border)
    np.testing.assert_allclose(gx, cv2.Sobel(img, cv2.CV_64F, 1, 0, borderType=cv_border))
    np.testing.assert_allclose(gy, cv2.Sobel(img, cv2.CV_64F, 0, 1, borderType=cv_border))
    expected = np.hypot(cv2.Sobel(img, cv2.CV_64F, 1, 0, borderType=cv_border),
                        cv2.Sobel(img, cv2.CV_64F, 0, 1, borderType=cv_border))
    np.testing.assert_allclose(sobel_magnitude(img, border), expected)


@pytest.mark.parametrize(("border", "cv_border"), BORDERS)
@pytest.mark.parametrize("shape", [(3, 3), (2, 2), (5, 4), (1, 7)])
def test_correlate2d_matches_filter2d(border, cv_border, shape):
    rng = np.random.default_rng(sum(shape))
    img = rng.integers(0, 256, (30, 41), dtype=np.uint8)
    kernel = rng.normal(size=shape)
    expected = cv2.filter2D(img.astype(np.float64), -1, kernel, borderType=cv_border)
    np.testing.assert_allclose(correlate2d(img, kernel, border), expected, atol=1e-9)


@pytest.mark.parametrize(("border", "cv_border"), BORDERS)
def test_laplacian_matches_opencv(border, cv_border):
    img = np.random.default_rng(5).integers(0, 256, (25, 30), dtype=np.uint8)
    expected = cv2.Laplacian(img, cv2.CV_64F, ksize=1, borderType=cv_border)
    np.testing.assert_allclose(laplacian(img, border), expected)


def test_prewitt_and_roberts_find_a_step_edge():
    img = np.zeros((10, 10), dtype=np.uint8)
    img[:, 5:] = 200
    for fn in (prewitt_magnitude, roberts_magnitude, sobel_magnitude):
        m = fn(img)
        assert (m[:, 4:6].max(axis=1) > 0).all()     # every row responds at the edge
        assert m[:, :3].max() == 0 and m[:, 7:].max() == 0   # flat areas are zero


def test_log_peaks_on_a_thin_dark_line_and_zero_crossings_outline_it():
    img = np.full((40, 40), 200, dtype=np.uint8)
    img[:, 19:21] = 40                               # 2-px dark vertical crack
    r = log_filter(img, sigma=1.5)
    assert r[:, 19:21].mean() > 0                    # dark line -> positive LoG
    assert np.argmax(r[20]) in (19, 20)
    zc = zero_crossings(r, min_jump=1.0)
    assert zc[:, 15:25].any() and not zc[:, :10].any()


def test_edge_mask_otsu_and_fixed_threshold():
    m = np.zeros((10, 10))
    m[4:6] = 500.0
    np.testing.assert_array_equal(edge_mask(m), m > 0)
    np.testing.assert_array_equal(edge_mask(m, threshold=100), m > 100)
    assert not edge_mask(np.zeros((4, 4))).any()


def test_line_response_finds_dark_lines_in_all_directions():
    base = np.full((21, 21), 180, dtype=np.uint8)
    cases = {
        "horizontal": (np.s_[10, :], (10, 10)),
        "vertical": (np.s_[:, 10], (10, 10)),
    }
    for _, (sl, centre) in cases.items():
        img = base.copy()
        img[sl] = 60
        r = line_response(img)
        assert r[centre] == r.max() > 0
    diag = base.copy()
    np.fill_diagonal(diag, 60)
    assert line_response(diag)[10, 10] == line_response(diag).max()
    assert line_response(base).max() == 0           # flat image: no lines


def _cell_with_busbars(size=200):
    img = np.full((size, size), 190, dtype=np.uint8)
    for y in (size // 4, size // 2, 3 * size // 4):
        img[y - 2:y + 2, :] = 50                     # three horizontal busbars
    img[30:34, 60:90] = 50                           # one short crack, not a busbar
    return img


def test_hough_lines_finds_long_horizontal_segments():
    img = _cell_with_busbars()
    segments = hough_lines(img < 100, min_length=150)
    assert segments
    # Busbars are 4 px thick, so a segment may tilt by up to 3 px (about 1 degree)
    # inside a band; anything steeper would be wrong.
    assert all(abs(y1 - y2) <= 3 for _, y1, _, y2 in segments)


def test_busbar_mask_covers_busbars_but_not_the_crack():
    img = _cell_with_busbars()
    mask = busbar_mask(img)
    assert mask.dtype == bool
    for y in (50, 100, 150):
        assert mask[y, 20:180].mean() > 0.9
    assert not mask[31, 60:90].any()


def test_busbar_mask_empty_on_a_clean_cell():
    assert not busbar_mask(np.full((100, 100), 190, dtype=np.uint8)).any()


def test_cell_roi_excludes_dark_frame_and_applies_margin():
    from src.segmentation import cell_roi
    image = np.zeros((100, 120), dtype=np.uint8)
    image[10:90, 20:100] = 200
    image[40:60, 50:70] = 10   # dark defect inside the cell stays inside the mask
    roi = cell_roi(image)
    assert roi[10:90, 20:100].all() and roi.sum() == 80 * 80
    shrunk = cell_roi(image, margin=5)
    assert shrunk.sum() == 70 * 70 and shrunk[15, 25] and not shrunk[14, 25]


def test_cell_roi_is_empty_for_a_flat_image():
    from src.segmentation import cell_roi
    assert not cell_roi(np.zeros((32, 32), dtype=np.uint8)).any()
