"""FastAPI service exposing SolarScan's classical image-processing pipelines."""

import base64
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from api.pipelines import (
    REPO_ROOT,
    list_pipelines,
    load_active_pipeline,
    normalize_pipeline_key,
)
from api.results import DEFAULT_LOG_PATH, load_results_summary
from src import frequency
from src.data import IN_SCOPE_CLASSES, load_annotations, load_image
from src.metrics import box_union_iou, count_error, detection_prf
from src.pipeline import run, scale_config
from src.run_pipeline import to_uint8_image

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_XML_BYTES = 2 * 1024 * 1024  # 2 MB
MAX_IMAGE_DIM = 4096
STAGE_MAX_DIM = 512


def _cors_origins() -> list[str]:
    raw = os.environ.get("SOLARSCAN_CORS_ORIGINS", "*").strip()
    if raw == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _safe_suffix(filename: str | None, fallback: str) -> str:
    if not filename:
        return fallback
    suffix = Path(filename).suffix.lower()
    if suffix and len(suffix) <= 10 and suffix[1:].isalnum():
        return suffix
    return fallback


async def _read_bounded(upload: UploadFile, max_bytes: int, label: str) -> bytes:
    """Read an uploaded file incrementally while enforcing a strict size cap."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 256 * 1024
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            limit_mb = max_bytes // (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"{label} exceeds the {limit_mb} MB size limit.",
            )
        chunks.append(chunk)
    payload = b"".join(chunks)
    if not payload:
        raise HTTPException(status_code=400, detail=f"{label} file is empty.")
    return payload


def _encode_stage_png(array: np.ndarray, max_dim: int = STAGE_MAX_DIM) -> dict[str, Any]:
    """Convert a stage image or mask to a base64 PNG downscaled to <= ``max_dim`` px."""
    is_mask = array.dtype == np.bool_
    img = to_uint8_image(array)
    height, width = img.shape
    if max(height, width) > max_dim:
        scale = max_dim / float(max(height, width))
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
        img = cv2.resize(img, (new_w, new_h), interpolation=interp)
    ok, encoded = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode stage image as PNG.")
    return {
        "dtype": "bool" if is_mask else "uint8",
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
        "png_base64": base64.b64encode(encoded.tobytes()).decode("ascii"),
    }


def _encode_spectrum_png(log_spec: np.ndarray, vmax: float) -> str:
    """Render a centred log-magnitude spectrum as a high-contrast base64 PNG."""
    denom = vmax if vmax > 0 else 1.0
    norm = np.clip(255.0 * log_spec / denom, 0.0, 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    h, w = colored.shape[:2]
    if max(h, w) > STAGE_MAX_DIM:
        scale = STAGE_MAX_DIM / float(max(h, w))
        colored = cv2.resize(
            colored,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, encoded = cv2.imencode(".png", colored)
    if not ok:
        raise RuntimeError("Failed to encode spectrum image as PNG.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _load_uploaded_grayscale(payload: bytes, filename: str | None) -> np.ndarray:
    """Decode uploaded image bytes with ``src.data.load_image`` without keeping files."""
    suffix = _safe_suffix(filename, ".png")
    with tempfile.TemporaryDirectory(prefix="solarscan_") as tmp_dir:
        tmp_path = Path(tmp_dir) / f"upload{suffix}"
        tmp_path.write_bytes(payload)
        try:
            image = load_image(tmp_path)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=400,
                detail="Could not decode image. Upload a valid JPEG, PNG, BMP, or TIFF.",
            ) from exc

    height, width = image.shape
    if height > MAX_IMAGE_DIM or width > MAX_IMAGE_DIM:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Image dimensions ({width}x{height} px) exceed the "
                f"{MAX_IMAGE_DIM} px limit."
            ),
        )
    return image


def _parse_uploaded_annotation(
    payload: bytes,
    filename: str | None,
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Parse an uploaded Pascal VOC XML with ``src.data.load_annotations``."""
    suffix = _safe_suffix(filename, ".xml")
    with tempfile.TemporaryDirectory(prefix="solarscan_xml_") as tmp_dir:
        tmp_path = Path(tmp_dir) / f"annotation{suffix}"
        tmp_path.write_bytes(payload)
        try:
            return load_annotations(tmp_path)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid Pascal VOC XML annotation: {exc}",
            ) from exc


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def create_app(
    repo_root: Path = REPO_ROOT,
    log_path: Path = DEFAULT_LOG_PATH,
) -> FastAPI:
    """Create the configured FastAPI application."""
    app = FastAPI(
        title="SolarScan API",
        version="1.0.0",
        description=(
            "Training-free classical digital image processing API for solar-cell "
            "electroluminescence defect localization."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/")
    def index() -> dict[str, Any]:
        """Service metadata and available endpoints."""
        return {
            "service": "SolarScan API",
            "endpoints": [
                "/api/health",
                "/api/pipelines",
                "/api/analyze",
                "/api/results",
                "/api/notch-preview",
            ],
        }

    @app.get("/api/health")
    def health() -> dict[str, str]:
        """Liveness check."""
        return {"status": "ok"}

    @app.get("/api/pipelines")
    def get_pipelines() -> dict[str, Any]:
        """Return active Pipeline A, B, and C definitions read from YAML configs."""
        return {"pipelines": list_pipelines(repo_root=repo_root)}

    @app.get("/api/results")
    def get_results() -> dict[str, Any]:
        """Return live experiment summaries parsed from ``experiments/experiment_log.csv``."""
        if not log_path.is_file():
            raise HTTPException(
                status_code=500,
                detail="Experiment log file could not be found on the server.",
            )
        return load_results_summary(log_path=log_path)

    @app.post("/api/analyze")
    async def analyze(
        image: UploadFile = File(...),
        pipeline: str = Form("c"),
        annotation: UploadFile | None = File(None),
    ) -> dict[str, Any]:
        """Run Pipeline A, B, or C on an uploaded EL cell and return boxes and stages."""
        try:
            key = normalize_pipeline_key(pipeline)
            config, config_path, is_tuned = load_active_pipeline(
                key, repo_root=repo_root
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        image_bytes = await _read_bounded(image, MAX_IMAGE_BYTES, "Image")
        xml_bytes: bytes | None = None
        xml_filename: str | None = None
        if annotation is not None and annotation.filename:
            xml_bytes = await _read_bounded(annotation, MAX_XML_BYTES, "Annotation XML")
            xml_filename = annotation.filename

        def _compute_analyze() -> dict[str, Any]:
            gray = _load_uploaded_grayscale(image_bytes, image.filename)
            result = run(gray, config)

            ordered_stages: list[tuple[str, np.ndarray, float | None]] = [
                ("input", gray, None),
                *(
                    (stage_name, stage_img, result.timings_s.get(stage_name))
                    for stage_name, stage_img in result.stages.items()
                ),
                ("final_mask", result.mask, result.timings_s.get("measurement")),
            ]
            encoded_stages = [
                {
                    "name": name,
                    "time_s": time_s,
                    **_encode_stage_png(stage_arr),
                }
                for name, stage_arr, time_s in ordered_stages
            ]

            ground_truth_payload: dict[str, Any] | None = None
            if xml_bytes is not None:
                parsed_gt = _parse_uploaded_annotation(xml_bytes, xml_filename)
                gt_boxes = [box for _, box in parsed_gt]
                prf_03 = _prf(*detection_prf(result.boxes, gt_boxes, iou_thr=0.3))
                prf_05 = _prf(*detection_prf(result.boxes, gt_boxes, iou_thr=0.5))
                ground_truth_payload = {
                    "count": len(gt_boxes),
                    "boxes": [list(box) for box in gt_boxes],
                    "objects": [
                        {
                            "class_name": class_name,
                            "box": list(box),
                            "in_scope": class_name in IN_SCOPE_CLASSES,
                        }
                        for class_name, box in parsed_gt
                    ],
                    "box_union_iou": box_union_iou(result.boxes, gt_boxes, gray.shape),
                    "count_error": count_error(result.count, len(gt_boxes)),
                    "detection_at_0_3": prf_03,
                    "detection_at_0_5": prf_05,
                }

            return {
                "pipeline": key,
                "pipeline_name": str(config.get("name", f"pipeline_{key}")),
                "config_path": config_path.relative_to(repo_root).as_posix(),
                "is_tuned": is_tuned,
                "image_shape": [int(gray.shape[0]), int(gray.shape[1])],
                "effective_config": scale_config(config, int(gray.shape[1])),
                "decision": result.decision,
                "count": result.count,
                "area_pct": result.area_pct,
                "boxes": [list(box) for box in result.boxes],
                "timings_s": result.timings_s,
                "total_time_s": float(sum(result.timings_s.values())),
                "stages": encoded_stages,
                "ground_truth": ground_truth_payload,
            }

        return await run_in_threadpool(_compute_analyze)

    @app.post("/api/notch-preview")
    async def notch_preview(
        image: UploadFile = File(...),
        n_peaks: int = Form(4),
        d0: float = Form(3.0),
        exclude: float = Form(10.0),
        active_peaks: str | None = Form(None),
    ) -> dict[str, Any]:
        """Run ``src.frequency`` busbar notch on an EL image for interactive inspection."""
        if not 1 <= n_peaks <= 8:
            raise HTTPException(status_code=400, detail="n_peaks must be between 1 and 8.")
        if not 1.0 <= d0 <= 30.0:
            raise HTTPException(status_code=400, detail="d0 must be between 1 and 30.")
        if not 1.0 <= exclude <= 100.0:
            raise HTTPException(status_code=400, detail="exclude must be between 1 and 100.")

        image_bytes = await _read_bounded(image, MAX_IMAGE_BYTES, "Image")

        def _compute_notch() -> dict[str, Any]:
            gray = _load_uploaded_grayscale(image_bytes, image.filename)
            height, width = gray.shape

            peaks = frequency.find_spectrum_peaks(gray, n_peaks=n_peaks, exclude=exclude)
            selected_indices = list(range(len(peaks)))
            if active_peaks is not None and active_peaks.strip():
                try:
                    parsed = json.loads(active_peaks)
                    if not isinstance(parsed, list) or not all(
                        isinstance(i, int) for i in parsed
                    ):
                        raise ValueError("active_peaks must be a JSON list of integers")
                    selected_indices = [i for i in parsed if 0 <= i < len(peaks)]
                except (json.JSONDecodeError, ValueError) as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

            selected_peaks = [peaks[i] for i in selected_indices]
            transfer_h = frequency.notch_filter(gray.shape, selected_peaks, d0)
            notched = frequency.apply_frequency_filter(gray, transfer_h)

            spec_before = frequency.log_spectrum(gray)
            spec_after = frequency.log_spectrum(notched)
            vmax = float(spec_before.max())

            power = np.abs(frequency.dft_centered(gray)) ** 2
            power[height // 2, width // 2] = 0.0
            total_power = float(power.sum())
            energy_removed_pct = (
                float(100.0 * power[transfer_h == 0].sum() / total_power)
                if total_power > 0
                else 0.0
            )

            peak_items = []
            for idx, (row, col) in enumerate(peaks):
                sym_row = 2 * (height // 2) - row
                sym_col = 2 * (width // 2) - col
                dr = row - height // 2
                dc = col - width // 2
                cycles = float(np.hypot(dr / height, dc / width))
                period_px = round(1.0 / cycles, 1) if cycles > 0 else None
                peak_items.append(
                    {
                        "index": idx,
                        "active": idx in selected_indices,
                        "row": row,
                        "col": col,
                        "row_norm": row / height,
                        "col_norm": col / width,
                        "sym_row": sym_row,
                        "sym_col": sym_col,
                        "sym_row_norm": sym_row / height,
                        "sym_col_norm": sym_col / width,
                        "offset": [dr, dc],
                        "period_px": period_px,
                    }
                )

            return {
                "image_shape": [height, width],
                "n_peaks": n_peaks,
                "d0": d0,
                "exclude": exclude,
                "energy_removed_pct": round(energy_removed_pct, 2),
                "peaks": peak_items,
                "original_png_base64": _encode_stage_png(gray)["png_base64"],
                "notched_png_base64": _encode_stage_png(notched)["png_base64"],
                "spectrum_before_png_base64": _encode_spectrum_png(spec_before, vmax),
                "spectrum_after_png_base64": _encode_spectrum_png(spec_after, vmax),
                "transfer_h_png_base64": _encode_stage_png(
                    (transfer_h * 255.0).astype(np.uint8)
                )["png_base64"],
            }

        return await run_in_threadpool(_compute_notch)

    return app


app = create_app()
