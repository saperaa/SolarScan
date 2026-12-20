"""Tests for the SolarScan FastAPI backend, including parity with ``app/app.py``."""

import base64
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import MAX_IMAGE_BYTES, create_app
from api.pipelines import resolve_config_path
from src.config import load_pipeline_config
from src.data import load_annotations, load_image
from src.metrics import box_union_iou, count_error
from src.run_pipeline import process_image


def _make_cell_png(tmp_path: Path, size: int = 256) -> tuple[Path, bytes]:
    """Create a synthetic grayscale EL-like cell with dark busbars and two defects."""
    y, x = np.mgrid[0:size, 0:size]
    radial = np.hypot(y - size / 2.0, x - size / 2.0) / (size / 2.0)
    cell = 195.0 - 45.0 * np.clip(radial, 0.0, 1.0) ** 2
    # Horizontal periodic busbars
    for row in range(size // 4, size, size // 4):
        cell[row - 2:row + 2, :] = 35.0
    # Two dark defects
    cell[40:68, 70:110] = 20.0
    cell[150:168, 130:190] = 15.0
    img = np.clip(np.rint(cell), 0, 255).astype(np.uint8)
    path = tmp_path / "synthetic_cell.png"
    assert cv2.imwrite(str(path), img)
    return path, path.read_bytes()


def _make_voc_xml(tmp_path: Path) -> tuple[Path, bytes]:
    """Create a Pascal VOC XML with two in-scope boxes."""
    xml = (
        "<annotation>"
        "<object><name>crack</name>"
        "<bndbox><xmin>71</xmin><ymin>41</ymin><xmax>110</xmax><ymax>68</ymax></bndbox>"
        "</object>"
        "<object><name>black_core</name>"
        "<bndbox><xmin>131</xmin><ymin>151</ymin><xmax>190</xmax><ymax>168</ymax></bndbox>"
        "</object>"
        "</annotation>"
    )
    path = tmp_path / "synthetic_cell.xml"
    path.write_text(xml, encoding="utf-8")
    return path, path.read_bytes()


def test_health_and_pipelines() -> None:
    client = TestClient(create_app())
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}

    pipes_resp = client.get("/api/pipelines")
    assert pipes_resp.status_code == 200
    pipes = pipes_resp.json()["pipelines"]
    assert [p["id"] for p in pipes] == ["a", "b", "c"]
    by_id = {p["id"]: p for p in pipes}
    assert by_id["a"]["has_frequency_notch"] is False
    assert by_id["b"]["has_frequency_notch"] is False
    assert by_id["c"]["has_frequency_notch"] is True
    assert by_id["c"]["stages"][0]["output_type"] == "uint8 (H, W)"
    assert any(s["output_type"] == "bool (H, W)" for s in by_id["c"]["stages"])


def test_tuned_configs_take_precedence(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parent.parent
    (tmp_path / "configs" / "tuned").mkdir(parents=True)
    for key in ("a", "b", "c"):
        shutil.copy2(repo / "configs" / f"pipeline_{key}.yaml", tmp_path / "configs")
    shutil.copy2(
        repo / "configs" / "pipeline_c.yaml",
        tmp_path / "configs" / "tuned" / "pipeline_c.yaml",
    )

    client = TestClient(create_app(repo_root=tmp_path))
    pipes = {p["id"]: p for p in client.get("/api/pipelines").json()["pipelines"]}
    assert pipes["a"]["is_tuned"] is False
    assert pipes["c"]["is_tuned"] is True
    assert pipes["c"]["config_path"] == "configs/tuned/pipeline_c.yaml"


@pytest.mark.parametrize("pipeline_key", ["a", "b", "c"])
def test_analyze_matches_core_and_gradio_app(tmp_path: Path, pipeline_key: str) -> None:
    img_path, img_bytes = _make_cell_png(tmp_path, size=640)
    xml_path, xml_bytes = _make_voc_xml(tmp_path)

    repo = Path(__file__).resolve().parent.parent
    config_path, _ = resolve_config_path(pipeline_key, repo_root=repo)
    cfg = load_pipeline_config(config_path)
    gray = load_image(img_path)
    expected = process_image(gray, cfg)
    gt_boxes = [box for _, box in load_annotations(xml_path)]

    client = TestClient(create_app())
    resp = client.post(
        "/api/analyze",
        data={"pipeline": pipeline_key},
        files={
            "image": ("cell.png", img_bytes, "image/png"),
            "annotation": ("cell.xml", xml_bytes, "application/xml"),
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["pipeline"] == pipeline_key
    assert body["image_shape"] == [640, 640]
    assert body["decision"] == expected.decision
    assert body["count"] == expected.count
    assert body["area_pct"] == pytest.approx(expected.area_pct)
    assert body["boxes"] == [list(box) for box in expected.boxes]

    # Verify every stage PNG decodes and is downscaled to <= 512 px.
    stage_names = [s["name"] for s in body["stages"]]
    assert stage_names == ["input", *expected.stages.keys(), "final_mask"]
    for stage in body["stages"]:
        assert max(stage["width"], stage["height"]) <= 512
        raw = base64.b64decode(stage["png_base64"])
        decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        assert decoded is not None
        assert decoded.shape[:2] == (stage["height"], stage["width"])

    # Verify GT evaluation matches app/app.py exactly.
    gt = body["ground_truth"]
    assert gt is not None
    assert gt["count"] == len(gt_boxes)
    assert gt["boxes"] == [list(box) for box in gt_boxes]
    assert gt["box_union_iou"] == pytest.approx(
        box_union_iou(expected.boxes, gt_boxes, gray.shape)
    )
    assert gt["count_error"] == count_error(expected.count, len(gt_boxes))


def test_analyze_validation_errors(tmp_path: Path) -> None:
    _, img_bytes = _make_cell_png(tmp_path, size=128)
    client = TestClient(create_app())

    bad_pipe = client.post(
        "/api/analyze",
        data={"pipeline": "z"},
        files={"image": ("cell.png", img_bytes, "image/png")},
    )
    assert bad_pipe.status_code == 400

    bad_img = client.post(
        "/api/analyze",
        data={"pipeline": "c"},
        files={"image": ("bad.png", b"not-a-valid-image", "image/png")},
    )
    assert bad_img.status_code == 400

    too_big = client.post(
        "/api/analyze",
        data={"pipeline": "c"},
        files={"image": ("huge.png", b"\x00" * (MAX_IMAGE_BYTES + 1), "image/png")},
    )
    assert too_big.status_code == 413

    bad_xml = client.post(
        "/api/analyze",
        data={"pipeline": "c"},
        files={
            "image": ("cell.png", img_bytes, "image/png"),
            "annotation": ("bad.xml", b"<annotation><broken>", "application/xml"),
        },
    )
    assert bad_xml.status_code == 400

    wide_img = np.zeros((8, 4097), dtype=np.uint8)
    ok, wide_buf = cv2.imencode(".png", wide_img)
    assert ok
    too_wide = client.post(
        "/api/analyze",
        data={"pipeline": "a"},
        files={"image": ("wide.png", wide_buf.tobytes(), "image/png")},
    )
    assert too_wide.status_code == 400
    assert "4096" in too_wide.json()["detail"]


def test_results_picks_up_future_tuned_and_test_rows(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parent.parent
    log_copy = tmp_path / "experiment_log.csv"
    shutil.copy2(repo / "experiments" / "experiment_log.csv", log_copy)
    extra_rows = (
        '\n2026-12-20-pipeline_c-tuned,2026-12-20,saperaa,pipeline_c_tuned,full,adaptive,'
        '"{}",0,620.0,box_union_iou_mean,0.4120,"dev split, 3150 images; tuned"'
        '\n2026-12-20-pipeline_c-tuned,2026-12-20,saperaa,pipeline_c_tuned,full,adaptive,'
        '"{}",0,620.0,box_union_iou_std,0.2950,"dev split, 3150 images; tuned"'
        '\n2026-12-20-pipeline_c-tuned,2026-12-20,saperaa,pipeline_c_tuned,full,adaptive,'
        '"{}",0,620.0,f1_iou0.3,0.1450,"dev split, 3150 images; tuned"'
        '\n2026-12-20-pipeline_c-tuned,2026-12-20,saperaa,pipeline_c_tuned,full,adaptive,'
        '"{}",0,620.0,count_error_mean,12.4000,"dev split, 3150 images; tuned"'
        '\n2026-12-22-pipeline_c-test,2026-12-22,saperaa,pipeline_c,test,adaptive,'
        '"{}",0,198.0,box_union_iou_mean,0.3980,"held-out test split, 1000 images"'
        '\n2026-12-22-pipeline_c-test,2026-12-22,saperaa,pipeline_c,test,adaptive,'
        '"{}",0,198.0,f1_iou0.3,0.1380,"held-out test split, 1000 images"\n'
    )
    with log_copy.open("a", encoding="utf-8") as fh:
        fh.write(extra_rows)

    client = TestClient(create_app(log_path=log_copy))
    body = client.get("/api/results").json()
    assert body["has_test_results"] is True
    assert {run["run_id"] for run in body["test_results"]} >= {"2026-12-22-pipeline_c-test"}
    assert all(run["split"] == "test" for run in body["test_results"])


def test_results_endpoint_reads_live_csv() -> None:
    client = TestClient(create_app())
    resp = client.get("/api/results")
    assert resp.status_code == 200
    body = resp.json()

    assert body["source"] == "experiments/experiment_log.csv"
    assert body["has_test_results"] is True
    assert [run["formatted"]["f1_iou0.3"] for run in body["test_results"]] == ["0.185"]
    assert body["headline"] is not None
    assert body["headline"]["split"] == "dev"
    assert body["headline"]["image_count"] == 3150
    assert body["headline"]["metrics"]["f1_iou0.3"]["formatted"] == "0.209"

    keys = [row["key"] for row in body["comparisons"]]
    assert "baseline_trivial" in keys
    assert "baseline_simple" in keys
    assert "pipeline_a" in keys

    by_key = {row["key"]: row for row in body["comparisons"]}
    assert by_key["baseline_simple"]["formatted"]["f1_iou0.3"] == "0.008"
    assert by_key["baseline_simple"]["formatted"]["count_error_mean"] == "93.0"
    assert by_key["pipeline_a"]["formatted"]["f1_iou0.3"] == "0.209"

    assert len(body["segmentation_study"]["threshold"]) == 4
    assert len(body["segmentation_study"]["detector"]) == 5
    assert len(body["psnr_study"]["conditions"]) == 8
    assert body["morphology_study"]["element_is_smoke_test"] is False


def test_notch_preview_endpoint(tmp_path: Path) -> None:
    _, img_bytes = _make_cell_png(tmp_path, size=256)
    client = TestClient(create_app())
    resp = client.post(
        "/api/notch-preview",
        data={"n_peaks": "4", "d0": "3", "exclude": "10", "active_peaks": "[0, 1]"},
        files={"image": ("cell.png", img_bytes, "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["peaks"]) == 4
    assert [p["active"] for p in body["peaks"]] == [True, True, False, False]
    assert body["energy_removed_pct"] >= 0.0
    assert body["notched_png_base64"]
    assert body["spectrum_before_png_base64"]
