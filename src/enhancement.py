import numpy as np
import cv2
from src.restoration import median_filter


def negative(img):
    """
    Apply negative transformation to a grayscale image.

    Input: uint8 image (0-255).
    Output: uint8 image (0-255).
    """
    return 255 - img


def log_transform(img):
    """
    Apply logarithmic transformation to a grayscale image.

    Input: uint8 image (0-255).
    Output: uint8 image (0-255).
    """
    img_float = img.astype(np.float64)

    c = 255 / np.log1p(255)
    result = c * np.log1p(img_float)

    return np.clip(result, 0, 255).astype(np.uint8)


def gamma_correction(img, gamma):
    """
    Apply gamma correction to a grayscale image.

    Input: uint8 image (0-255), positive gamma value.
    Output: uint8 image (0-255).
    """
    if gamma <= 0:
        raise ValueError("Gamma must be positive")

    img_float = img.astype(np.float64) / 255.0

    result = 255 * (img_float ** gamma)

    return np.clip(result, 0, 255).astype(np.uint8)


def contrast_stretch(img, low_pct, high_pct):
    """
    Apply contrast stretching using percentile limits.

    Input: uint8 image (0-255).
    Output: uint8 image (0-255).
    """
    low = np.percentile(img, low_pct)
    high = np.percentile(img, high_pct)

    if high <= low:
        return np.zeros_like(img)

    result = (img.astype(np.float64) - low) * 255 / (high - low)

    return np.clip(result, 0, 255).astype(np.uint8)


def histogram_equalization(img):
    """
    Apply histogram equalization using NumPy.

    Input: uint8 image (0-255).
    Output: uint8 image (0-255).
    """

    hist = np.bincount(img.ravel(), minlength=256)

    # Handle images containing only one intensity value
    if np.count_nonzero(hist) <= 1:
        return img.copy()

    cdf = hist.cumsum()
    cdf_min = cdf[np.flatnonzero(cdf)[0]]

    total_pixels = img.size

    lookup_table = np.round(
        255 * (cdf - cdf_min) / (total_pixels - cdf_min)
    )

    lookup_table = np.clip(
        lookup_table, 0, 255
    ).astype(np.uint8)

    return lookup_table[img]


def clahe(img, clip, tiles):
    """
    Apply CLAHE to a grayscale image.

    Input: uint8 image (0-255).
    Output: uint8 image (0-255).
    """
    clahe_obj = cv2.createCLAHE(
        clipLimit=clip,
        tileGridSize=tiles
    )

    return clahe_obj.apply(img)


def convolve2d(img, kernel, border):
    """
    Apply 2D convolution using NumPy.

    Input: Grayscale image and 2D kernel.
    Output: float64 image.
    Border modes: zero, replicate, reflect.
    """
    if not isinstance(img, np.ndarray) or img.ndim != 2 or img.size == 0:
        raise ValueError("img must be a nonempty 2D array")
    img = img.astype(np.float64, copy=False)
    kernel = np.asarray(kernel, dtype=np.float64)

    if (
        kernel.ndim != 2
        or kernel.size == 0
        or any(size % 2 == 0 for size in kernel.shape)
    ):
        raise ValueError("Kernel dimensions must be nonempty and odd")
    if not np.all(np.isfinite(kernel)):
        raise ValueError("kernel must contain only finite values")

    pad_h = kernel.shape[0] // 2
    pad_w = kernel.shape[1] // 2

    if border == "zero":
        padded = np.pad(
            img,
            ((pad_h, pad_h), (pad_w, pad_w)),
            mode="constant"
        )

    elif border == "replicate":
        padded = np.pad(
            img,
            ((pad_h, pad_h), (pad_w, pad_w)),
            mode="edge"
        )

    elif border == "reflect":
        padded = np.pad(
            img,
            ((pad_h, pad_h), (pad_w, pad_w)),
            mode="reflect"
        )

    else:
        raise ValueError("Invalid border mode")

    flipped_kernel = np.flip(kernel)
    output = np.zeros(img.shape, dtype=np.float64)

    # Iterate over kernel positions, not image pixels. Each iteration performs
    # one whole-image multiply-add in compiled NumPy code.
    height, width = img.shape
    kh, kw = kernel.shape
    for row in range(kh):
        for col in range(kw):
            weight = flipped_kernel[row, col]
            if weight == 0.0:
                continue
            output += weight * padded[
                row:row + height,
                col:col + width
            ]

    return output


def mean_filter(img, ksize, border="reflect"):
    """
    Apply mean filtering to reduce image noise.

    Input: uint8 image (0-255).
    Output: uint8 image (0-255).
    """
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError("ksize must be a positive odd number")

    kernel = np.ones(
        (ksize, ksize),
        dtype=np.float64
    )

    kernel /= (ksize * ksize)

    result = convolve2d(img, kernel, border)

    return np.clip(
        np.round(result), 0, 255
    ).astype(np.uint8)


def separable_convolve(img, kernel_1d, border):
    """
    Convolve with the outer product of ``kernel_1d`` with itself, as two 1D passes.

    Same result as ``convolve2d(img, np.outer(k, k), border)`` for a symmetric kernel,
    with 2k instead of k*k multiply-adds per pixel (speed optimization, bonus).
    Input: 2D image. Output: float64 image. Border modes: zero, replicate, reflect.
    """
    if not isinstance(img, np.ndarray) or img.ndim != 2 or img.size == 0:
        raise ValueError("img must be a nonempty 2D array")
    k = np.asarray(kernel_1d, dtype=np.float64)
    if k.ndim != 1 or k.size % 2 == 0:
        raise ValueError("kernel_1d must be 1D with an odd length")
    modes = {"zero": "constant", "replicate": "edge", "reflect": "reflect"}
    if border not in modes:
        raise ValueError("Invalid border mode")
    pad = k.size // 2
    padded = np.pad(img.astype(np.float64, copy=False), pad, mode=modes[border])
    height, width = img.shape
    flipped = k[::-1]
    rows = np.zeros((height + 2 * pad, width), dtype=np.float64)
    for col, weight in enumerate(flipped):
        rows += weight * padded[:, col:col + width]
    output = np.zeros((height, width), dtype=np.float64)
    for row, weight in enumerate(flipped):
        output += weight * rows[row:row + height, :]
    return output


def gaussian_filter(img, ksize, sigma, border="reflect"):
    """
    Apply Gaussian filtering to reduce image noise.

    The 2D Gaussian is separable, so it is applied as two 1D passes
    (``separable_convolve``); the result equals the 2D convolution.

    Input: uint8 image (0-255).
    Output: uint8 image (0-255).
    """
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError("ksize must be a positive odd number")

    if sigma <= 0:
        raise ValueError("sigma must be positive")

    ax = np.arange(
        -(ksize // 2),
        ksize // 2 + 1
    )

    g = np.exp(-(ax**2) / (2 * sigma**2))
    # Normalise so that the 2D kernel outer(g, g) sums to 1, as before.
    g /= np.sqrt(np.outer(g, g).sum())

    result = separable_convolve(img, g, border)

    return np.clip(
        np.round(result), 0, 255
    ).astype(np.uint8)


def median_smooth(img, ksize, border="reflect"):
    """
    Apply median filtering to remove salt-and-pepper noise.

    Input: uint8 image (0-255).
    Output: uint8 image (0-255).
    """
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError("ksize must be a positive odd number")

    if border not in ("reflect", "replicate", "zero"):
        raise ValueError("Invalid border mode")

    return median_filter(img, size=ksize, border=border)


def laplacian_sharpen(img, alpha):
    """
    Sharpen a grayscale image using the Laplacian operator.

    Input: uint8 image (0-255), sharpening strength alpha.
    Output: uint8 image (0-255).
    """
    kernel = np.array([
        [0, 1, 0],
        [1, -4, 1],
        [0, 1, 0]
    ], dtype=np.float64)

    laplacian = convolve2d(
        img, kernel, border="reflect"
    )

    result = img.astype(np.float64) - alpha * laplacian

    return np.clip(
        result, 0, 255
    ).astype(np.uint8)


def gradient_sharpen(img):
    """
    Sharpen a grayscale image using Sobel gradients.

    Input: uint8 image (0-255).
    Output: uint8 image (0-255).
    """
    gx_kernel = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float64)

    gy_kernel = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ], dtype=np.float64)

    gx = convolve2d(
        img, gx_kernel, border="reflect"
    )

    gy = convolve2d(
        img, gy_kernel, border="reflect"
    )

    magnitude = np.sqrt(gx**2 + gy**2)

    result = img.astype(np.float64) + magnitude

    return np.clip(
        result, 0, 255
    ).astype(np.uint8)


def flatten_background(img, ksize):
    """
    Flatten uneven background illumination using OpenCV box blur.

    Input: uint8 image (0-255).
    Output: uint8 image (0-255).
    """
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError("ksize must be a positive odd number")

    background = cv2.blur(
        img,
        (ksize, ksize),
        borderType=cv2.BORDER_REFLECT_101
    )

    img_float = img.astype(np.float64)
    background_float = background.astype(np.float64)

    result = (
        img_float
        - background_float
        + np.mean(background_float)
    )

    return np.clip(result, 0, 255).astype(np.uint8)


def gamma(img, gamma):
    """Config-facing alias for :func:`gamma_correction`."""
    return gamma_correction(img, gamma)


def gaussian(img, ksize, sigma):
    """Config-facing alias for :func:`gaussian_filter`."""
    return gaussian_filter(img, ksize, sigma)
