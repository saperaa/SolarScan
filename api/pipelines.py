"""Pipeline configuration discovery and metadata helpers for the SolarScan API."""

from pathlib import Path
from typing import Any

from src.block_diagrams import STAGE_TITLES, pipeline_blocks
from src.config import load_pipeline_config

REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_KEYS = ("a", "b", "c")

_OP_LABELS = {
    "contrast_stretch": "contrast stretch",
    "gamma": "gamma correction",
    "histogram_equalization": "histogram equalization",
    "clahe": "CLAHE",
    "mean": "mean smoothing",
    "gaussian": "Gaussian smoothing",
    "median": "median filter",
    "flatten_background": "background flattening",
    "arithmetic_mean": "arithmetic mean",
    "geometric_mean": "geometric mean",
    "harmonic_mean": "harmonic mean",
    "contraharmonic": "contraharmonic mean",
    "alpha_trimmed": "alpha-trimmed mean",
    "max": "max filter",
    "min": "min filter",
    "midpoint": "midpoint filter",
    "notch": "Fourier busbar notch",
    "lowpass": "frequency low-pass",
    "opening": "opening",
    "closing": "closing",
    "erosion": "erosion",
    "dilation": "dilation",
    "fill_holes": "hole filling",
}

_SEG_LABELS = {
    "global": "global threshold",
    "otsu": "Otsu threshold",
    "adaptive": "adaptive threshold",
    "sobel": "Sobel edges",
    "prewitt": "Prewitt edges",
    "roberts": "Roberts edges",
    "lines": "line detector",
    "log": "LoG detector",
}


def normalize_pipeline_key(raw: str) -> str:
    """Normalize a pipeline selector such as ``'c'`` or ``'pipeline_c'`` to ``a|b|c``."""
    key = raw.strip().lower()
    if key.startswith("pipeline_"):
        key = key.removeprefix("pipeline_")
    if key not in PIPELINE_KEYS:
        raise ValueError(
            f"Unsupported pipeline {raw!r}. Choose one of: {', '.join(PIPELINE_KEYS)}."
        )
    return key


def resolve_config_path(key: str, repo_root: Path = REPO_ROOT) -> tuple[Path, bool]:
    """Return ``(path, is_tuned)``, preferring ``configs/tuned/`` when present."""
    normalized = normalize_pipeline_key(key)
    tuned = repo_root / "configs" / "tuned" / f"pipeline_{normalized}.yaml"
    if tuned.is_file():
        return tuned, True
    base = repo_root / "configs" / f"pipeline_{normalized}.yaml"
    if base.is_file():
        return base, False
    raise FileNotFoundError(f"Pipeline config not found for pipeline {normalized!r}")


def _describe_pipeline(config: dict[str, Any]) -> str:
    """Build a concise one-line description directly from the active YAML stages."""
    parts: list[str] = []
    for stage in ("enhancement", "restoration", "frequency"):
        ops = config.get(stage) or []
        names = [_OP_LABELS.get(str(op.get("op")), str(op.get("op"))) for op in ops]
        if names:
            parts.append(" + ".join(names))

    seg = config.get("segmentation") or {}
    seg_name = _SEG_LABELS.get(str(seg.get("method")), str(seg.get("method", "segment")))
    if seg.get("exclude_busbars"):
        seg_name = f"{seg_name} (Hough busbar mask)"
    parts.append(seg_name)

    morph = config.get("morphology") or []
    morph_names = [_OP_LABELS.get(str(op.get("op")), str(op.get("op"))) for op in morph]
    if morph_names:
        parts.append(" + ".join(morph_names))

    if not parts:
        return "Classical image-processing pipeline."
    summary = " -> ".join(parts)
    return summary[0].upper() + summary[1:]


def _has_frequency_notch(config: dict[str, Any]) -> bool:
    """Return True when the pipeline executes a frequency-domain notch operation."""
    return any(op.get("op") == "notch" for op in (config.get("frequency") or []))


def load_active_pipeline(
    key: str,
    repo_root: Path = REPO_ROOT,
) -> tuple[dict[str, Any], Path, bool]:
    """Load the active YAML config for pipeline ``a``, ``b``, or ``c``."""
    config_path, is_tuned = resolve_config_path(key, repo_root=repo_root)
    return load_pipeline_config(config_path), config_path, is_tuned


def describe_pipeline_entry(key: str, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Return structured metadata and typed stage blocks for one pipeline."""
    normalized = normalize_pipeline_key(key)
    config, config_path, is_tuned = load_active_pipeline(normalized, repo_root=repo_root)
    blocks = pipeline_blocks(config)
    stages = [
        {
            "id": stage_id,
            "title": "Input" if stage_id == "input" else STAGE_TITLES.get(stage_id, stage_id),
            "operations": lines,
            "output_type": out_type,
        }
        for stage_id, lines, out_type in blocks
    ]
    return {
        "id": normalized,
        "name": str(config.get("name", f"pipeline_{normalized}")),
        "label": f"Pipeline {normalized.upper()}",
        "description": _describe_pipeline(config),
        "config_path": config_path.relative_to(repo_root).as_posix(),
        "is_tuned": is_tuned,
        "reference_width": config.get("reference_width"),
        "has_frequency_notch": _has_frequency_notch(config),
        "stages": stages,
        "config": config,
    }


def list_pipelines(repo_root: Path = REPO_ROOT) -> list[dict[str, Any]]:
    """Return metadata for Pipelines A, B, and C read directly from YAML configs."""
    return [describe_pipeline_entry(key, repo_root=repo_root) for key in PIPELINE_KEYS]
