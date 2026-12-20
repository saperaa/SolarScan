"""Live parser for ``experiments/experiment_log.csv`` used by ``GET /api/results``."""

import json
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

from src.results_table import read_log

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_PATH = REPO_ROOT / "experiments" / "experiment_log.csv"

_IMAGE_COUNT_RE = re.compile(r"(\d[\d,]*)[- ]images?")
_DEV_FULL_COUNT = 3150
_TEST_FULL_COUNT = 1000

_PIPELINE_LABELS = {
    "baseline_trivial": "Baseline 1 — threshold 127",
    "baseline_simple": "Baseline 2 — Otsu + 3×3 opening",
    "pipeline_a": "Pipeline A",
    "pipeline_b": "Pipeline B",
    "pipeline_c": "Pipeline C",
}


def _parse_float(raw: str | None) -> float | None:
    if raw is None or not str(raw).strip():
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _parse_json(raw: str | None) -> dict[str, Any]:
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {}


def _extract_image_count(notes: str, params: dict[str, Any]) -> int | None:
    match = _IMAGE_COUNT_RE.search(notes)
    if match:
        return int(match.group(1).replace(",", ""))
    n_images = params.get("n_images")
    if isinstance(n_images, int):
        return n_images
    return None


def _detect_split(row: dict[str, str]) -> tuple[str, float | None]:
    """Detect whether a CSV row belongs to ``test`` or ``dev`` and return its value."""
    test_val = _parse_float(row.get("metric_value_test"))
    dev_val = _parse_float(row.get("metric_value_dev"))
    run_id = (row.get("run_id") or "").lower()
    notes = (row.get("notes") or "").lower()
    if test_val is not None:
        return "test", test_val
    stage = (row.get("stage") or "").lower()
    if (
        stage == "test"
        or "test split" in notes
        or "test.txt" in notes
        or "held-out test" in notes
        or run_id.endswith("-test")
    ):
        return "test", dev_val
    return "dev", dev_val


def _format_metrics(metrics: dict[str, float]) -> dict[str, str]:
    """Format metrics using the exact rounding rules of ``src/results_table.py``."""
    formatted: dict[str, str] = {}
    mean_iou = metrics.get("box_union_iou_mean")
    std_iou = metrics.get("box_union_iou_std")
    if mean_iou is not None:
        formatted["box_union_iou"] = f"{mean_iou:.3f} ± {(std_iou or 0.0):.3f}"
        formatted["box_union_iou_mean"] = f"{mean_iou:.3f}"
        formatted["box_union_iou_std"] = f"{(std_iou or 0.0):.3f}"
    for key in ("f1_iou0.3", "precision_iou0.3", "recall_iou0.3", "f1_iou0.5"):
        if key in metrics:
            formatted[key] = f"{metrics[key]:.3f}"
    if "count_error_mean" in metrics:
        formatted["count_error_mean"] = f"{metrics['count_error_mean']:,.1f}"
    if "time_per_image_s" in metrics:
        formatted["time_per_image_s"] = f"{metrics['time_per_image_s']:.2f}"
    if "psnr_mean" in metrics:
        formatted["psnr_mean"] = f"{metrics['psnr_mean']:.2f}"
    return formatted


def _group_runs(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Aggregate long-form CSV metric rows into one dict per distinct run."""
    grouped: OrderedDict[tuple[str, str, str, str, str], dict[str, Any]] = OrderedDict()
    for row in rows:
        run_id = row.get("run_id", "")
        # Superseded runs and the noisy robustness runs are not headline results.
        if run_id.endswith("-preroi") or ("-sigma" in run_id and "-sigma0-" not in run_id):
            continue
        split, value = _detect_split(row)
        key = (
            row.get("run_id", ""),
            row.get("pipeline", ""),
            row.get("stage", ""),
            row.get("method", ""),
            row.get("params", ""),
        )
        if key not in grouped:
            params = _parse_json(row.get("params"))
            notes = row.get("notes", "")
            image_count = _extract_image_count(notes, params)
            is_full = (
                image_count is not None
                and (
                    (split == "dev" and image_count >= _DEV_FULL_COUNT)
                    or (split == "test" and image_count >= _TEST_FULL_COUNT)
                )
            )
            is_smoke = (
                split == "dev"
                and image_count is not None
                and image_count < 50
            )
            grouped[key] = {
                "run_id": row.get("run_id", ""),
                "date": row.get("date", ""),
                "author": row.get("author", ""),
                "pipeline": row.get("pipeline", ""),
                "stage": row.get("stage", ""),
                "method": row.get("method", ""),
                "params": params,
                "seed": int(row["seed"]) if (row.get("seed") or "").isdigit() else None,
                "time_s": _parse_float(row.get("time_s")),
                "split": split,
                "image_count": image_count,
                "is_full_split": is_full,
                "is_smoke_test": is_smoke,
                "is_tuned": "tuned" in row.get("run_id", "").lower()
                or "tuned" in row.get("pipeline", "").lower()
                or "tuned" in notes.lower(),
                "notes": notes,
                "metrics": {},
            }
        metric_name = row.get("metric_name", "")
        if metric_name and value is not None:
            grouped[key]["metrics"][metric_name] = value

    runs = list(grouped.values())
    for run in runs:
        run["formatted"] = _format_metrics(run["metrics"])
    return runs


def _pick_latest_pipeline_run(
    runs: list[dict[str, Any]],
    target: str,
    *,
    split: str = "dev",
) -> dict[str, Any] | None:
    """Pick the best canonical full-split run for a baseline or pipeline."""
    full_split = [r for r in runs if r["split"] == split and r["is_full_split"]]

    if target in ("baseline_trivial", "baseline_simple"):
        matches = [
            r for r in full_split
            if r["pipeline"] == target and r["stage"] == "full"
        ]
        return matches[-1] if matches else None

    def _is_canonical_stage(run: dict[str, Any]) -> bool:
        if run["stage"] in ("morphology", "restoration", "data"):
            return False
        blob = f"{run['run_id']} {run['pipeline']} {run['notes']}".lower()
        excluded = (
            "ablation",
            "no_busbars",
            "no_notch",
            "no_flatten",
            "detector-",
            "threshold-global",
            "threshold-adaptive",
        )
        return not any(tok in blob for tok in excluded)

    # Prefer explicit tuned full-pipeline runs, then untuned full runs, then canonical ref.
    tuned_full = [
        r for r in full_split
        if _is_canonical_stage(r)
        and (
            r["pipeline"] in (target, f"{target}_tuned", f"tuned_{target}", f"tuned/{target}")
            or (r["pipeline"].startswith(target) and r["is_tuned"])
        )
        and r["is_tuned"]
    ]
    if tuned_full:
        return tuned_full[-1]

    direct_full = [
        r for r in full_split
        if _is_canonical_stage(r) and r["pipeline"] == target
    ]
    if direct_full:
        return direct_full[-1]

    # Pipeline A's canonical full-dev run currently lives in the segmentation otsu study.
    if target == "pipeline_a":
        ref_matches = [
            r for r in full_split
            if r["pipeline"] == "pipeline_a-threshold-otsu"
        ]
        if ref_matches:
            return ref_matches[-1]

    return None


def _build_comparisons(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build the primary Baselines vs Pipelines A/B/C comparison rows (dev split)."""
    order = (
        "baseline_trivial",
        "baseline_simple",
        "pipeline_a",
        "pipeline_b",
        "pipeline_c",
    )
    rows: list[dict[str, Any]] = []
    for key in order:
        run = _pick_latest_pipeline_run(runs, key, split="dev")
        if run is None:
            continue
        label = _PIPELINE_LABELS[key]
        if run["is_tuned"]:
            label = f"{label} (tuned)"
        rows.append(
            {
                "key": key,
                "label": label,
                **run,
            }
        )
    return rows


def _pct_change(current: float | None, baseline: float | None) -> float | None:
    if current is None or baseline is None or baseline == 0.0:
        return None
    val = round(100.0 * (current - baseline) / baseline, 1)
    return 0.0 if val == 0.0 else val


def _build_headline(comparisons: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Select the headline pipeline vs Baseline 2 for the Home page."""
    by_key = {row["key"]: row for row in comparisons}
    baseline = by_key.get("baseline_simple")
    candidates = [
        by_key[k] for k in ("pipeline_c", "pipeline_b", "pipeline_a") if k in by_key
    ]
    if not candidates or baseline is None:
        return None

    # Prefer the highest-F1 full-dev pipeline (tie-breaking C > B > A).
    subject = max(
        candidates,
        key=lambda row: (
            row["metrics"].get("f1_iou0.3", -1.0),
            {"pipeline_c": 3, "pipeline_b": 2, "pipeline_a": 1}.get(row["key"], 0),
        ),
    )

    s_m = subject["metrics"]
    b_m = baseline["metrics"]
    return {
        "subject_key": subject["key"],
        "subject_label": subject["label"],
        "subject_run_id": subject["run_id"],
        "baseline_label": baseline["label"],
        "baseline_run_id": baseline["run_id"],
        "split": subject["split"],
        "image_count": subject["image_count"],
        "metrics": {
            "f1_iou0.3": {
                "value": s_m.get("f1_iou0.3"),
                "formatted": subject["formatted"].get("f1_iou0.3"),
                "baseline_value": b_m.get("f1_iou0.3"),
                "baseline_formatted": baseline["formatted"].get("f1_iou0.3"),
                "delta_pct": _pct_change(s_m.get("f1_iou0.3"), b_m.get("f1_iou0.3")),
            },
            "count_error_mean": {
                "value": s_m.get("count_error_mean"),
                "formatted": subject["formatted"].get("count_error_mean"),
                "baseline_value": b_m.get("count_error_mean"),
                "baseline_formatted": baseline["formatted"].get("count_error_mean"),
                "delta_pct": _pct_change(
                    s_m.get("count_error_mean"), b_m.get("count_error_mean")
                ),
            },
            "box_union_iou": {
                "mean": s_m.get("box_union_iou_mean"),
                "std": s_m.get("box_union_iou_std"),
                "formatted": subject["formatted"].get("box_union_iou"),
                "mean_formatted": subject["formatted"].get("box_union_iou_mean"),
                "std_formatted": subject["formatted"].get("box_union_iou_std"),
                "baseline_mean": b_m.get("box_union_iou_mean"),
                "baseline_formatted": baseline["formatted"].get("box_union_iou_mean"),
                "delta_pct": _pct_change(
                    s_m.get("box_union_iou_mean"), b_m.get("box_union_iou_mean")
                ),
            },
        },
    }


def _build_segmentation_study(runs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Split segmentation study runs into threshold vs edge/line detector studies."""
    threshold_rows: list[dict[str, Any]] = []
    detector_rows: list[dict[str, Any]] = []
    for run in runs:
        if run["stage"] != "segmentation" or run["split"] != "dev":
            continue
        p = run["pipeline"].lower()
        notes = run["notes"].lower()
        if "detector" in p or "detector/" in notes:
            detector_rows.append(run)
        else:
            threshold_rows.append(run)
    return {"threshold": threshold_rows, "detector": detector_rows}


def _build_psnr_study(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Group restoration PSNR study rows by noise type and noise level."""
    conditions: OrderedDict[tuple[str, float], dict[str, Any]] = OrderedDict()
    sample_info: dict[str, Any] = {"split": "dev", "image_count": None, "date": None}

    for run in runs:
        if run["pipeline"] != "psnr_study" and run["stage"] != "restoration":
            continue
        if "psnr_mean" not in run["metrics"]:
            continue
        noise = str(run["params"].get("noise", "unknown"))
        level = float(run["params"].get("level", 0.0))
        key = (noise, level)
        if key not in conditions:
            conditions[key] = {
                "noise": noise,
                "level": level,
                "split": run["split"],
                "image_count": run["image_count"],
                "filters": [],
            }
        conditions[key]["filters"].append(
            {
                "method": run["method"],
                "psnr_mean": run["metrics"]["psnr_mean"],
                "formatted": run["formatted"].get("psnr_mean"),
            }
        )
        if sample_info["image_count"] is None:
            sample_info["image_count"] = run["image_count"]
            sample_info["date"] = run["date"]

    for cond in conditions.values():
        non_baseline = [f for f in cond["filters"] if f["method"] != "none"]
        best = max(non_baseline, key=lambda f: f["psnr_mean"]) if non_baseline else None
        cond["best_method"] = best["method"] if best else None

    return {
        "split": sample_info["split"],
        "image_count": sample_info["image_count"],
        "date": sample_info["date"],
        "conditions": list(conditions.values()),
    }


def _build_morphology_study(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Collect structuring-element and order (Ablation 4) morphology study runs."""
    element_runs: list[dict[str, Any]] = []
    order_runs: list[dict[str, Any]] = []
    for run in runs:
        if run["stage"] != "morphology" or run["split"] != "dev":
            continue
        if "order" in run["run_id"].lower() or "order" in run["method"].lower():
            order_runs.append(run)
        else:
            element_runs.append(run)

    # Prefer full-dev element runs if present; otherwise expose smoke runs flagged clearly.
    full_elements = [r for r in element_runs if r["is_full_split"]]
    active_elements = full_elements if full_elements else element_runs
    return {
        "element": active_elements,
        "element_is_smoke_test": bool(active_elements) and not bool(full_elements),
        "order": order_runs,
    }


def _build_ablations(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect logged ablation runs (including busbar removal and morphology order)."""
    matches: list[dict[str, Any]] = []
    for run in runs:
        if run["split"] != "dev":
            continue
        blob = f"{run['run_id']} {run['pipeline']} {run['stage']} {run['notes']}".lower()
        if any(
            token in blob
            for token in (
                "ablation",
                "no_busbars",
                "order-open_close",
                "order-close_open",
                "no_notch",
                "no_flatten",
            )
        ):
            matches.append(run)
    return matches


def load_results_summary(log_path: Path = DEFAULT_LOG_PATH) -> dict[str, Any]:
    """Read ``experiment_log.csv`` and return structured summaries for the site."""
    raw_rows = read_log(log_path)
    runs = _group_runs(raw_rows)
    comparisons = _build_comparisons(runs)
    headline = _build_headline(comparisons)
    test_results = [r for r in runs if r["split"] == "test"]
    resolution_study = [
        r for r in runs if r["stage"] == "data" and r["split"] == "dev"
    ]

    return {
        "source": "experiments/experiment_log.csv",
        "total_runs": len(runs),
        "has_test_results": bool(test_results),
        "headline": headline,
        "comparisons": comparisons,
        "segmentation_study": _build_segmentation_study(runs),
        "psnr_study": _build_psnr_study(runs),
        "morphology_study": _build_morphology_study(runs),
        "resolution_study": resolution_study,
        "ablations": _build_ablations(runs),
        "test_results": test_results,
        "runs": runs,
    }
