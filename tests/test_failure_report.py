import json

from src.failure_report import categorise, worst


def _row(iou, gt, pred, fn=0, image_id="x"):
    return {"image_id": image_id, "box_union_iou": str(iou), "fn_iou_0_3": str(fn),
            "ground_truth_boxes": json.dumps(gt), "predicted_boxes": json.dumps(pred)}


def test_categories():
    small = [[0, 0, 99, 99]]            # 1% of a 1024² image
    large = [[0, 0, 511, 511]]          # 25%
    assert categorise(_row(0.9, large, large)) == "ok"
    assert categorise(_row(0.0, small, [])) == "small_or_thin"
    assert categorise(_row(0.0, large, [])) == "large_missed"
    assert categorise(_row(0.1, large, [[600, 600, 700, 700]])) == "box_mismatch"
    assert categorise(_row(0.0, [], [[0, 0, 9, 9]])) == "false_alarm"
    assert categorise(_row(1.0, [], [])) == "ok"


def test_worst_breaks_ties_by_missed_boxes():
    rows = [_row(0.0, [], [], fn=1, image_id="a"), _row(0.0, [], [], fn=3, image_id="b"),
            _row(0.5, [], [], image_id="c")]
    assert [r["image_id"] for r in worst(rows, 2)] == ["b", "a"]
