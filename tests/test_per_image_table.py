from src.per_image_table import merge

HEADER = ("image_id,box_union_iou,predicted_count,count_error,f1_0_3,"
          "ground_truth_count,ground_truth_classes\n")


def test_merge_joins_runs_by_image(tmp_path):
    for name, iou in (("a", "0.5"), ("b", "0.25")):
        d = tmp_path / name
        d.mkdir()
        (d / "per_image.csv").write_text(HEADER + f'img1,{iou},2,1,0.5,1,"[""crack""]"\n')
    rows = merge({"a": tmp_path / "a", "b": tmp_path / "b"})
    assert len(rows) == 1
    assert rows[0]["a_box_union_iou"] == "0.5000"
    assert rows[0]["b_box_union_iou"] == "0.2500"
    assert rows[0]["a_predicted_count"] == "2"
