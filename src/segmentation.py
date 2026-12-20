"""Thresholding and segmentation of dark defect candidates.

Owner: Segmentation Engineer (role 5, Mohamed Alaa).

Defects in EL images are darker than the active cell, so every mask returned here is a
``bool`` (H, W) array where True marks a dark pixel (a defect candidate). Inputs are
``uint8`` (H, W) grayscale images with values 0-255.

NumPy implementations (checked against libraries in ``tests/test_segmentation.py``):
    - ``otsu_threshold``      vs ``skimage.filters.threshold_otsu`` and OpenCV's Otsu
    - ``adaptive_threshold``  vs ``cv2.adaptiveThreshold`` (mean method)
    - ``sobel_magnitude``     vs ``cv2.Sobel`` (graded second NumPy function, role 5)
    - ``correlate2d`` (used by Sobel, Prewitt, Roberts, Laplacian, line detectors)
      vs ``cv2.filter2D``

Library-based: ``log_filter`` (scipy), ``hough_lines`` / ``busbar_mask`` (OpenCV Hough).
"""

import cv2
import numpy as np
from scipy import ndimage


def _check_image(image: np.ndarray) -> None:
    """Require a non-empty ``uint8`` (H, W) array."""
    if not isinstance(image, np.ndarray) or image.ndim != 2 or image.size == 0:
        raise ValueError("image must be a non-empty 2-D array")
    if image.dtype != np.uint8:
        raise ValueError("image must have dtype uint8 (values 0-255)")


def otsu_threshold(image: np.ndarray) -> int:
    """Otsu's threshold, written in NumPy.

    For every candidate threshold k the pixels split into class 0 (values <= k) and
    class 1 (values > k). Otsu picks the k that maximises the between-class variance

        sigma_B^2(k) = w0(k) * w1(k) * (mu0(k) - mu1(k))^2

    where w0, w1 are the class probabilities and mu0, mu1 the class means.

    Args:
        image: ``uint8`` (H, W) grayscale image, 0-255.

    Returns:
        Threshold k as an int in [0, 255]. Pixels <= k are the dark class. For an image
        with a single gray level, that level is returned.
    """
    _check_image(image)
    hist = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    levels = np.arange(256, dtype=np.float64)

    w0 = np.cumsum(hist)                      # pixels with value <= k
    w1 = hist.sum() - w0                      # pixels with value > k
    sum0 = np.cumsum(hist * levels)
    sum1 = sum0[-1] - sum0

    valid = (w0 > 0) & (w1 > 0)
    if not valid.any():
        return int(image.flat[0])

    mu0 = np.divide(sum0, w0, out=np.zeros(256), where=valid)
    mu1 = np.divide(sum1, w1, out=np.zeros(256), where=valid)
    between = np.where(valid, w0 * w1 * (mu0 - mu1) ** 2, -1.0)
    return int(np.argmax(between))


def threshold_mask(image: np.ndarray, t: int, dark_objects: bool = True) -> np.ndarray:
    """Binary mask from a global threshold.

    Args:
        image: ``uint8`` (H, W) image, 0-255.
        t: Threshold in [0, 255].
        dark_objects: If True (EL defects), True where pixel <= t; else True where > t.

    Returns:
        ``bool`` (H, W) mask, True = defect candidate.
    """
    _check_image(image)
    if not 0 <= int(t) <= 255:
        raise ValueError("t must be in [0, 255]")
    return image <= t if dark_objects else image > t


def _box_mean_replicate(image: np.ndarray, block_size: int) -> np.ndarray:
    """Local mean over a block_size x block_size window, replicate border, rounded.

    Uses an integral image (summed-area table), so the cost does not depend on the block
    size. Rounding is half-to-even, the same rule OpenCV uses when it stores the mean.
    """
    pad = block_size // 2
    padded = np.pad(image.astype(np.float64), pad, mode="edge")
    integral = np.pad(padded.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    h, w = image.shape
    b = block_size
    window_sum = (
        integral[b:b + h, b:b + w]
        - integral[0:h, b:b + w]
        - integral[b:b + h, 0:w]
        + integral[0:h, 0:w]
    )
    return np.rint(window_sum / (b * b))


def adaptive_threshold(
    image: np.ndarray, block_size: int, c: int, dark_objects: bool = True
) -> np.ndarray:
    """Local-mean adaptive threshold, written in NumPy.

    Each pixel is compared with the mean of its block_size x block_size neighbourhood
    (replicate border). With ``dark_objects`` it is a candidate when
    ``pixel <= local_mean - c``, which handles the uneven brightness across an EL cell
    that defeats a single global threshold.

    Args:
        image: ``uint8`` (H, W) image, 0-255.
        block_size: Odd window size >= 3.
        c: Integer offset subtracted from the local mean.
        dark_objects: If False, candidates are pixels > local_mean - c instead.

    Returns:
        ``bool`` (H, W) mask, True = defect candidate. Matches
        ``cv2.adaptiveThreshold(..., ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY_INV, ...)``.
    """
    _check_image(image)
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be an odd integer >= 3")
    if int(c) != c:
        raise ValueError("c must be an integer")
    mean = _box_mean_replicate(image, block_size)
    dark = image.astype(np.float64) - mean <= -int(c)
    return dark if dark_objects else ~dark


# --- Edge detection (Phase 3) ------------------------------------------------------------

_PAD_MODES = {"zero": "constant", "replicate": "edge", "reflect": "reflect"}

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
ROBERTS_1 = np.array([[1, 0], [0, -1]], dtype=np.float64)
ROBERTS_2 = np.array([[0, 1], [-1, 0]], dtype=np.float64)
LAPLACIAN_4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)

# Gonzalez & Woods line detectors. Each responds positively to a BRIGHT 1-px line, so a
# dark crack gives a strongly negative response; line_response flips the sign.
LINE_KERNELS = {
    "horizontal": np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]], dtype=np.float64),
    "diagonal_45": np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]], dtype=np.float64),
    "vertical": np.array([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]], dtype=np.float64),
    "diagonal_-45": np.array([[-1, -1, 2], [-1, 2, -1], [2, -1, -1]], dtype=np.float64),
}


def correlate2d(image: np.ndarray, kernel: np.ndarray, border: str = "reflect") -> np.ndarray:
    """2-D correlation written in NumPy (the operation ``cv2.filter2D`` performs).

    Loops over the kernel positions, not the pixels: each step adds one shifted copy of
    the padded image times one kernel weight, so a 3x3 kernel is 9 whole-array
    operations whatever the image size.

    Args:
        image: (H, W) image, any numeric dtype.
        kernel: (kh, kw) kernel. The anchor is element ``(kh // 2, kw // 2)``, as in
            OpenCV, so a 2x2 kernel looks one pixel up and left of the output pixel.
        border: ``"zero"``, ``"replicate"`` or ``"reflect"`` (reflect = OpenCV's default
            BORDER_REFLECT_101: the edge pixel is not repeated).

    Returns:
        ``float64`` (H, W) response.
    """
    if border not in _PAD_MODES:
        raise ValueError("border must be 'zero', 'replicate' or 'reflect'")
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("image must be 2-D")
    kh, kw = kernel.shape
    top, left = kh // 2, kw // 2
    padded = np.pad(img, ((top, kh - 1 - top), (left, kw - 1 - left)),
                    mode=_PAD_MODES[border])
    h, w = img.shape
    out = np.zeros((h, w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            if kernel[i, j] != 0:
                out += kernel[i, j] * padded[i:i + h, j:j + w]
    return out


def sobel_gradients(
    image: np.ndarray, border: str = "reflect"
) -> tuple[np.ndarray, np.ndarray]:
    """Sobel derivatives in NumPy: ``(gx, gy)`` as ``float64`` (H, W).

    gx responds to vertical edges (intensity changing along x), gy to horizontal ones.
    Same values as ``cv2.Sobel(image, cv2.CV_64F, 1, 0)`` and ``(0, 1)`` with the matching
    border.
    """
    return correlate2d(image, SOBEL_X, border), correlate2d(image, SOBEL_X.T, border)


def sobel_magnitude(image: np.ndarray, border: str = "reflect") -> np.ndarray:
    """Sobel gradient magnitude ``sqrt(gx**2 + gy**2)``, written in NumPy.

    Args:
        image: ``uint8`` (H, W) image, 0-255.
        border: ``"zero"``, ``"replicate"`` or ``"reflect"``.

    Returns:
        ``float64`` (H, W) magnitude, >= 0 (at most about 1442 for uint8 input).
    """
    _check_image(image)
    gx, gy = sobel_gradients(image, border)
    return np.hypot(gx, gy)


def prewitt_magnitude(image: np.ndarray, border: str = "reflect") -> np.ndarray:
    """Prewitt gradient magnitude (equal-weight 3x3 derivative), ``float64`` (H, W)."""
    _check_image(image)
    gx = correlate2d(image, PREWITT_X, border)
    gy = correlate2d(image, PREWITT_X.T, border)
    return np.hypot(gx, gy)


def roberts_magnitude(image: np.ndarray, border: str = "reflect") -> np.ndarray:
    """Roberts cross magnitude (2x2 diagonal differences), ``float64`` (H, W)."""
    _check_image(image)
    return np.hypot(correlate2d(image, ROBERTS_1, border),
                    correlate2d(image, ROBERTS_2, border))


def laplacian(image: np.ndarray, border: str = "reflect") -> np.ndarray:
    """4-neighbour Laplacian, ``float64`` (H, W). Equals ``cv2.Laplacian(ksize=1)``."""
    _check_image(image)
    return correlate2d(image, LAPLACIAN_4, border)


def log_filter(image: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Laplacian of Gaussian, ``float64`` (H, W) (``scipy.ndimage.gaussian_laplace``).

    A dark blob or line of width about 2*sigma gives a strong POSITIVE response at its
    centre, so LoG suits thin dark cracks.
    """
    _check_image(image)
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return ndimage.gaussian_laplace(image.astype(np.float64), sigma=sigma, mode="reflect")


def zero_crossings(response: np.ndarray, min_jump: float = 0.0) -> np.ndarray:
    """Mark pixels where ``response`` changes sign towards the right or bottom neighbour.

    Args:
        response: ``float64`` (H, W), e.g. from ``log_filter`` or ``laplacian``.
        min_jump: Minimum absolute difference across the crossing, to ignore noise.

    Returns:
        ``bool`` (H, W) edge mask.
    """
    r = np.asarray(response, dtype=np.float64)
    out = np.zeros(r.shape, dtype=bool)
    for a, b, sl in (
        (r[:, :-1], r[:, 1:], (slice(None), slice(None, -1))),
        (r[:-1, :], r[1:, :], (slice(None, -1), slice(None))),
    ):
        cross = (np.sign(a) * np.sign(b) < 0) & (np.abs(a - b) > min_jump)
        out[sl] |= cross
    return out


def edge_mask(magnitude: np.ndarray, threshold: float | None = None) -> np.ndarray:
    """Threshold an edge-strength map into a ``bool`` mask.

    With ``threshold=None`` the magnitude is rescaled to 0-255 and Otsu picks the cut,
    so the same rule works for Sobel, Prewitt, Roberts or LoG.
    """
    m = np.asarray(magnitude, dtype=np.float64)
    if threshold is not None:
        return m > threshold
    peak = m.max()
    if peak <= 0:
        return np.zeros(m.shape, dtype=bool)
    scaled = np.round(255.0 * m / peak).astype(np.uint8)
    return scaled > otsu_threshold(scaled)


def line_response(image: np.ndarray, border: str = "reflect") -> np.ndarray:
    """Strongest DARK thin-line response over the four 3x3 line detectors.

    Returns:
        ``float64`` (H, W); large where a 1-3 px dark line (crack, finger break) passes,
        in any of the four directions. Negative values are clipped to 0.
    """
    _check_image(image)
    responses = [-correlate2d(image, k, border) for k in LINE_KERNELS.values()]
    return np.clip(np.max(responses, axis=0), 0, None)


def hough_lines(
    mask: np.ndarray,
    min_length: int,
    max_gap: int = 5,
    votes: int | None = None,
) -> list[tuple[int, int, int, int]]:
    """Straight segments in a binary mask (probabilistic Hough, ``cv2.HoughLinesP``).

    Args:
        mask: ``bool`` (H, W).
        min_length: Shortest segment to keep, in pixels.
        max_gap: Largest gap bridged inside one segment.
        votes: Accumulator threshold; defaults to ``min_length // 2``.

    Returns:
        List of ``(x1, y1, x2, y2)`` segments.
    """
    m = np.asarray(mask, dtype=bool).astype(np.uint8) * 255
    lines = cv2.HoughLinesP(
        m, rho=1, theta=np.pi / 180,
        threshold=int(votes if votes is not None else max(min_length // 2, 1)),
        minLineLength=int(min_length), maxLineGap=int(max_gap),
    )
    if lines is None:
        return []
    return [tuple(int(v) for v in seg) for seg in np.asarray(lines).reshape(-1, 4)]


def busbar_mask(
    image: np.ndarray,
    min_fraction: float = 0.6,
    angle_tolerance_deg: float = 3.0,
    thickness: int | None = None,
) -> np.ndarray:
    """Mask of busbars: long, straight, dark lines running almost fully across the cell.

    Busbars are periodic dark stripes, horizontal or vertical. Cracks are rarely this
    long and this straight, so removing these lines removes a big source of false
    positives without touching most defects.

    Steps: Otsu dark mask -> Hough segments at least ``min_fraction`` of the cell side ->
    keep those within ``angle_tolerance_deg`` of horizontal or vertical -> draw them.

    Args:
        image: ``uint8`` (H, W).
        min_fraction: Minimum segment length as a fraction of min(H, W).
        angle_tolerance_deg: How far from 0 or 90 degrees a busbar may be.
        thickness: Drawn line width in pixels; default 1% of the image width (>= 3).

    Returns:
        ``bool`` (H, W), True on busbars.
    """
    _check_image(image)
    h, w = image.shape
    dark = threshold_mask(image, otsu_threshold(image))
    min_length = int(min_fraction * min(h, w))
    t = thickness if thickness is not None else max(3, round(0.01 * w))
    out = np.zeros((h, w), dtype=np.uint8)
    for x1, y1, x2, y2 in hough_lines(dark, min_length=min_length, max_gap=max(3, t)):
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) % 180
        off_axis = min(angle, abs(angle - 90), abs(angle - 180))
        if off_axis <= angle_tolerance_deg:
            cv2.line(out, (x1, y1), (x2, y2), color=1, thickness=int(t))
    return out.astype(bool)


def cell_roi(image: np.ndarray, margin: float = 0.0, min_fraction: float = 0.2) -> np.ndarray:
    """``bool`` mask of the solar cell itself, without the dark frame around it.

    EL cells are axis-aligned and glow brighter than the background. A row (column)
    belongs to the cell when at least ``min_fraction`` of its pixels are above the Otsu
    threshold; the cell is the rectangle spanned by the first and last such row and column,
    shrunk by ``margin`` pixels on every side so the bright rim is excluded too. Using row
    and column profiles keeps black-core cells (dark centre, bright rim) whole.

    Args:
        image: Grayscale uint8 array with shape (H, W).
        margin: Pixels removed inside each edge of the detected rectangle.
        min_fraction: Share of bright pixels a row or column needs to count as cell.

    Returns:
        A ``bool`` (H, W) mask, all False if no bright rows or columns are found.
    """
    _check_image(image)
    bright = image > otsu_threshold(image)
    rows = np.flatnonzero(bright.mean(axis=1) >= min_fraction)
    cols = np.flatnonzero(bright.mean(axis=0) >= min_fraction)
    roi = np.zeros(image.shape, dtype=bool)
    if rows.size == 0 or cols.size == 0:
        return roi
    m = int(round(margin))
    r0, r1 = rows[0] + m, rows[-1] - m
    c0, c1 = cols[0] + m, cols[-1] - m
    if r0 <= r1 and c0 <= c1:
        roi[r0:r1 + 1, c0:c1 + 1] = True
    return roi
