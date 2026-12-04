"""Tests for pipeline helpers owned by the Tech Lead."""

import cv2
import numpy as np
import pytest

from src.pipeline import (
    baseline_simple,
    baseline_trivial,
    boxes_to_mask,
    connected_components,
    measure_regions,
    run,
    scale_config,
)


def test_boxes_to_mask_hand_worked_6x6():
    # Box A covers x 0-2, y 0-1 (6 px); box B covers x 2-3, y 1-3 (6 px).
    # They share pixel (x=2, y=1), so the union has 6 + 6 - 1 = 11 pixels.
    mask = boxes_to_mask([(0, 0, 2, 1), (2, 1, 3, 3)], (6, 6))
    expected = np.array(
        [
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [0, 0, 1, 1, 0, 0],
            [0, 0, 1, 1, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=bool,
    )
    assert mask.dtype == bool
    assert mask.sum() == 11
    np.testing.assert_array_equal(mask, expected)


def test_boxes_to_mask_matches_opencv_filled_rectangles():
    rng = np.random.default_rng(0)
    boxes = []
    for _ in range(5):
        x0, y0 = rng.integers(0, 30, 2)
        boxes.append((int(x0), int(y0), int(x0 + rng.integers(0, 10)),
                      int(y0 + rng.integers(0, 10))))
    drawn = np.zeros((32, 40), dtype=np.uint8)
    for x0, y0, x1, y1 in boxes:
        cv2.rectangle(drawn, (x0, y0), (x1, y1), 255, thickness=-1)
    np.testing.assert_array_equal(boxes_to_mask(boxes, (32, 40)), drawn == 255)


def test_boxes_to_mask_empty_and_clipped():
    assert not boxes_to_mask([], (4, 4)).any()
    clipped = boxes_to_mask([(2, 2, 10, 10)], (4, 4))
    assert clipped.sum() == 4 and clipped[2:, 2:].all()


# --- connected_components (NumPy implementation, Tech Lead) ---------------------------

def _same_partition(labels_a, labels_b, mask):
    pairs = set(zip(labels_a[mask].tolist(), labels_b[mask].tolist()))
    return len(pairs) == len({a for a, _ in pairs}) == len({b for _, b in pairs})


def test_connected_components_hand_worked_5x5():
    # Two blobs. Blob A: (0,0),(0,1),(1,1),(2,2) - (1,1)->(2,2) is a DIAGONAL step,
    # so with 8-connectivity A is one region of 4 pixels.
    # Blob B: (3,4),(4,3),(4,4) - 3 pixels, not touching A.
    mask = np.array(
        [[1, 1, 0, 0, 0],
         [0, 1, 0, 0, 0],
         [0, 0, 1, 0, 0],
         [0, 0, 0, 0, 1],
         [0, 0, 0, 1, 1]],
        dtype=bool,
    )
    n, labels = connected_components(mask)
    expected = np.array(
        [[1, 1, 0, 0, 0],
         [0, 1, 0, 0, 0],
         [0, 0, 1, 0, 0],
         [0, 0, 0, 0, 2],
         [0, 0, 0, 2, 2]],
    )
    assert n == 2
    np.testing.assert_array_equal(labels, expected)
    assert np.bincount(labels.ravel()).tolist() == [18, 4, 3]


def test_connected_components_u_shape_merges_later():
    # A "U": the two arms only meet on the bottom row, so the union step must merge
    # two labels that started separately.
    mask = np.array(
        [[1, 0, 1],
         [1, 0, 1],
         [1, 1, 1]],
        dtype=bool,
    )
    n, labels = connected_components(mask)
    assert n == 1 and set(labels[mask].tolist()) == {1}


@pytest.mark.parametrize("density", [0.2, 0.5, 0.7])
def test_connected_components_matches_opencv(density):
    mask = np.random.default_rng(int(density * 10)).random((60, 80)) < density
    n, labels = connected_components(mask)
    n_cv, labels_cv = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    assert n == n_cv - 1
    assert _same_partition(labels, labels_cv, mask)


def test_connected_components_empty():
    n, labels = connected_components(np.zeros((4, 4), dtype=bool))
    assert n == 0 and not labels.any()


# --- measurement ------------------------------------------------------------------------

def test_measure_regions_boxes_area_and_aspect_filters():
    mask = np.zeros((20, 30), dtype=bool)
    mask[2:5, 2:5] = True        # 3x3 blob, area 9
    mask[10, 0:30] = True        # 1x30 line, aspect 30 (a grid line)
    mask[15, 20] = True          # single-pixel speck

    boxes, kept = measure_regions(mask)
    assert boxes == [(2, 2, 4, 4), (0, 10, 29, 10), (20, 15, 20, 15)]

    boxes, kept = measure_regions(mask, min_area=2, max_aspect=10)
    assert boxes == [(2, 2, 4, 4)]
    assert kept.sum() == 9 and kept.dtype == bool


# --- baselines and run ------------------------------------------------------------------

def _synthetic_cell():
    img = np.full((64, 64), 180, dtype=np.uint8)
    img[20:30, 10:40] = 40          # one dark defect
    img[50, 50] = 90                # one dark speck
    return img


def test_baseline_trivial_finds_dark_regions():
    result = baseline_trivial(_synthetic_cell())
    assert result.boxes == [(10, 20, 39, 29), (50, 50, 50, 50)]
    assert result.decision == "defective"
    assert result.mask.dtype == bool and result.mask.shape == (64, 64)
    assert result.area_pct == pytest.approx(100 * 301 / 4096)


def test_baseline_simple_opening_removes_speck():
    result = baseline_simple(_synthetic_cell())
    assert result.boxes == [(10, 20, 39, 29)]
    assert set(result.stages) == {"segmentation", "morphology"}
    assert set(result.timings_s) == {"segmentation", "morphology", "measurement"}


def test_clean_cell_gives_no_boxes():
    clean = np.full((32, 32), 200, dtype=np.uint8)
    assert baseline_trivial(clean).decision == "ok"


def test_run_reads_baseline_yaml_configs():
    import yaml

    img = _synthetic_cell()
    for name, fn in (("baseline_trivial", baseline_trivial),
                     ("baseline_simple", baseline_simple)):
        with open(f"configs/{name}.yaml", encoding="utf-8") as fh:
            config = yaml.safe_load(fh)
        assert run(img, config).boxes == fn(img).boxes


def test_run_rejects_unknown_operations_and_missing_parameters():
    img = _synthetic_cell()
    with pytest.raises(ValueError, match="unknown enhancement operation"):
        run(img, {"enhancement": [{"op": "sharpen_magic"}],
                  "segmentation": {"method": "otsu"}})
    with pytest.raises(ValueError, match="needs 'gamma'"):
        run(img, {"enhancement": [{"op": "gamma"}], "segmentation": {"method": "otsu"}})
    with pytest.raises(ValueError, match="unsupported segmentation"):
        run(img, {"segmentation": {"method": "magic"}})


# --- Phase 3: stage wiring and image-size scaling ---------------------------------------

def _crack_cell(size):
    """Bright cell with a dark horizontal crack and a dark blob, both relative to size."""
    img = np.full((size, size), 190, dtype=np.uint8)
    y, x0, x1 = size // 3, size // 5, size // 2
    img[y - size // 128:y + size // 128 + 1, x0:x1] = 60
    c = (2 * size) // 3
    img[c:c + size // 16, c:c + size // 16] = 40
    return img


def test_enhancement_restoration_frequency_stages_run_and_are_recorded():
    config = {
        "enhancement": [{"op": "contrast_stretch", "low_pct": 1, "high_pct": 99},
                        {"op": "gamma", "gamma": 0.9}],
        "restoration": [{"op": "median", "size": 3}],
        "frequency": [{"op": "lowpass", "kind": "gaussian", "d0": 40}],
        "segmentation": {"method": "otsu"},
        "morphology": [{"op": "opening", "shape": "square", "size": 3}],
        "measurement": {"min_area": 20},
    }
    result = run(_crack_cell(128), config)
    assert list(result.stages)[:3] == ["enhancement", "restoration", "frequency"]
    for stage in ("enhancement", "restoration", "frequency"):
        assert result.stages[stage].dtype == np.uint8
        assert stage in result.timings_s
    assert result.count >= 1


@pytest.mark.parametrize("name", ["pipeline_a", "pipeline_b", "pipeline_c"])
def test_pipeline_configs_run_end_to_end(name):
    import yaml

    with open(f"configs/{name}.yaml", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    result = run(_crack_cell(256), config)
    assert result.mask.dtype == bool and result.mask.shape == (256, 256)
    assert result.decision in ("ok", "defective")


@pytest.mark.parametrize("method", ["sobel", "prewitt", "roberts", "lines", "log"])
def test_edge_based_segmentation_methods(method):
    config = {"segmentation": {"method": method, "sigma": 1.5},
              "morphology": [{"op": "closing", "shape": "square", "size": 3}],
              "measurement": {"min_area": 5}}
    result = run(_crack_cell(128), config)
    assert result.count >= 1
    crack_row = 128 // 3
    assert result.mask[crack_row - 3:crack_row + 4, 30:60].any()


def test_exclude_busbars_removes_long_straight_lines():
    img = np.full((200, 200), 190, dtype=np.uint8)
    img[98:102, :] = 50                       # busbar across the whole cell
    img[30:34, 60:90] = 50                    # short crack
    seg = {"method": "otsu"}
    with_bars = run(img, {"segmentation": seg})
    without = run(img, {"segmentation": {**seg, "exclude_busbars": True}})
    assert with_bars.count == 2
    assert without.boxes == [(60, 30, 89, 33)]


def test_scale_config_scales_pixel_parameters_and_keeps_windows_odd():
    config = {
        "reference_width": 1024,
        "enhancement": [{"op": "gaussian", "ksize": 5, "sigma": 1.0},
                        {"op": "flatten_background", "ksize": 101}],
        "segmentation": {"method": "adaptive", "block_size": 51, "c": 5},
        "morphology": [{"op": "opening", "shape": "disk", "size": 3}],
        "measurement": {"min_area": 30, "max_aspect": 25},
    }
    half = scale_config(config, 512)
    assert half["enhancement"][0] == {"op": "gaussian", "ksize": 3, "sigma": 0.5}
    assert half["enhancement"][1]["ksize"] == 51
    assert half["segmentation"]["block_size"] == 25
    assert half["segmentation"]["c"] == 5                 # intensity offset: not scaled
    assert half["morphology"][0]["size"] == 3             # never below 3
    assert half["measurement"] == {"min_area": 8, "max_aspect": 25}
    assert scale_config(config, 1024) == config            # reference size: unchanged
    assert config["segmentation"]["block_size"] == 51      # input not modified


def test_scale_config_leaves_baselines_alone():
    from src.pipeline import BASELINE_SIMPLE

    assert scale_config(BASELINE_SIMPLE, 512) == BASELINE_SIMPLE


def test_same_cell_at_512_and_1024_gives_the_same_relative_result():
    config = {
        "reference_width": 1024,
        "segmentation": {"method": "adaptive", "block_size": 101, "c": 20},
        "morphology": [{"op": "opening", "shape": "square", "size": 5}],
        "measurement": {"min_area": 200},
    }
    small = run(_crack_cell(512), config)
    large = run(_crack_cell(1024), config)
    assert small.count == large.count >= 1
    for (a, b) in zip(small.boxes, large.boxes):
        assert np.allclose(np.array(a) * 2, b, atol=4)
    assert small.area_pct == pytest.approx(large.area_pct, rel=0.15)
