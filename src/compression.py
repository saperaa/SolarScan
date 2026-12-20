"""Lossless compression of the final output mask (bonus): run-length and Huffman coding.

The final pipeline's output is a binary defect mask. ``rle_encode`` stores it row-major
as the lengths of alternating runs (starting with a 0-run); ``huffman_code`` then builds
an optimal prefix code over those run lengths. Both are lossless: decoding gives the same
mask bit for bit. Sizes are counted in bits:

* raw mask: 1 bit per pixel (H x W bits);
* RLE: 32 bits per run (fixed-width integers);
* RLE + Huffman: the Huffman-coded run lengths plus the code table
  (32 bits per symbol for the value and 8 bits for its code length).

    python -m src.compression --image-dir <JPEGImages> --ids-file data/splits/dev.txt \
        --config configs/tuned/pipeline_a.yaml --out experiments/compression.json
"""

from __future__ import annotations

import argparse
import heapq
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import count
from pathlib import Path
from typing import Sequence

import numpy as np

from src import pipeline
from src.config import load_pipeline_config
from src.data import load_image
from src.evaluate import read_ids_file

RUN_BITS = 32
TABLE_BITS_PER_SYMBOL = 32 + 8


def rle_encode(mask: np.ndarray) -> list[int]:
    """Run lengths of a 2D bool mask in row-major order, starting with a 0-run."""
    flat = np.asarray(mask, dtype=bool).ravel()
    if flat.size == 0:
        return []
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate(([0], change, [flat.size]))
    runs = np.diff(bounds).tolist()
    return ([0] + runs) if flat[0] else runs


def rle_decode(runs: Sequence[int], shape: tuple[int, int]) -> np.ndarray:
    """Inverse of :func:`rle_encode`."""
    values = np.arange(len(runs)) % 2 == 1
    flat = np.repeat(values, runs)
    if flat.size != shape[0] * shape[1]:
        raise ValueError("run lengths do not match the shape")
    return flat.reshape(shape)


def huffman_code(symbols: Sequence[int]) -> dict[int, str]:
    """Optimal prefix code (symbol -> bit string) for the given symbol stream."""
    freq = Counter(symbols)
    if not freq:
        return {}
    if len(freq) == 1:
        return {next(iter(freq)): "0"}
    tie = count()
    heap = [(n, next(tie), {s: ""}) for s, n in freq.items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        n1, _, a = heapq.heappop(heap)
        n2, _, b = heapq.heappop(heap)
        merged = {s: "0" + c for s, c in a.items()}
        merged.update({s: "1" + c for s, c in b.items()})
        heapq.heappush(heap, (n1 + n2, next(tie), merged))
    return heap[0][2]


def huffman_decode(bits: str, code: dict[int, str]) -> list[int]:
    """Decode a bit string produced with ``code``."""
    inverse = {c: s for s, c in code.items()}
    out, current = [], ""
    for bit in bits:
        current += bit
        if current in inverse:
            out.append(inverse[current])
            current = ""
    if current:
        raise ValueError("trailing bits do not form a code word")
    return out


def compressed_sizes(mask: np.ndarray) -> dict[str, int]:
    """Raw, RLE and RLE+Huffman sizes in bits, after checking both decode exactly."""
    runs = rle_encode(mask)
    if not np.array_equal(rle_decode(runs, mask.shape), mask):
        raise AssertionError("RLE round trip failed")
    code = huffman_code(runs)
    bits = "".join(code[r] for r in runs)
    if huffman_decode(bits, code) != runs:
        raise AssertionError("Huffman round trip failed")
    return {"raw_bits": int(mask.size), "rle_bits": RUN_BITS * len(runs),
            "huffman_bits": len(bits) + TABLE_BITS_PER_SYMBOL * len(code)}


def _sizes(job: tuple[str, dict]) -> dict[str, int]:
    path, config = job
    return compressed_sizes(pipeline.run(load_image(path), config).mask)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--ids-file", default="data/splits/dev.txt")
    parser.add_argument("--config", default="configs/tuned/pipeline_a.yaml", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", default="experiments/compression.json", type=Path)
    args = parser.parse_args(argv)
    ids = read_ids_file(args.ids_file)[: args.limit]
    config = load_pipeline_config(args.config)
    jobs = [(str(args.image_dir / f"{i}.jpg"), config) for i in ids]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        sizes = list(pool.map(_sizes, jobs, chunksize=16))
    total = {k: sum(s[k] for s in sizes) for k in ("raw_bits", "rle_bits", "huffman_bits")}
    summary = {"images": len(sizes), "split": Path(args.ids_file).stem, **total,
               "ratio_rle": round(total["raw_bits"] / total["rle_bits"], 1),
               "ratio_rle_huffman": round(total["raw_bits"] / total["huffman_bits"], 1),
               "lossless": True}
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
