import numpy as np
import pytest

from src.compression import (compressed_sizes, huffman_code, huffman_decode, rle_decode,
                             rle_encode)


def test_rle_hand_worked():
    # 0 0 1 1 1 / 0 0 0 1 0 -> runs 2 zeros, 3 ones, 3 zeros, 1 one, 1 zero
    mask = np.array([[0, 0, 1, 1, 1], [0, 0, 0, 1, 0]], dtype=bool)
    assert rle_encode(mask) == [2, 3, 3, 1, 1]
    assert np.array_equal(rle_decode([2, 3, 3, 1, 1], mask.shape), mask)


def test_rle_starts_with_empty_zero_run_when_first_pixel_set():
    mask = np.array([[1, 1, 0]], dtype=bool)
    assert rle_encode(mask) == [0, 2, 1]
    assert np.array_equal(rle_decode(rle_encode(mask), mask.shape), mask)


def test_huffman_hand_worked_and_round_trip():
    # frequencies a=3, b=1, c=1: a gets a 1-bit code, b and c 2-bit codes
    symbols = [7, 7, 7, 9, 4]
    code = huffman_code(symbols)
    assert len(code[7]) == 1 and len(code[9]) == 2 and len(code[4]) == 2
    bits = "".join(code[s] for s in symbols)
    assert len(bits) == 7
    assert huffman_decode(bits, code) == symbols


def test_compressed_sizes_lossless_on_random_mask():
    rng = np.random.default_rng(0)
    mask = np.zeros((64, 64), dtype=bool)
    mask[10:30, 5:40] = True
    mask |= rng.random((64, 64)) > 0.995
    sizes = compressed_sizes(mask)
    assert sizes["raw_bits"] == 64 * 64
    assert sizes["huffman_bits"] < sizes["raw_bits"]


def test_rle_decode_rejects_wrong_shape():
    with pytest.raises(ValueError):
        rle_decode([2, 3], (2, 2))
