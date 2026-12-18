from src.smoothing_flatten_study import flatten_configs, kernel_configs, reference_config


def test_reference_drops_the_cell_mask():
    seg = reference_config()["segmentation"]
    assert "roi" not in seg and "roi_margin" not in seg


def test_kernel_configs_change_only_the_smoothing_step():
    ref = reference_config()
    pairs = kernel_configs(ref)
    assert [label for label, _ in pairs] == [
        "mean 3x3", "mean 5x5", "mean 7x7", "gaussian 3x3", "gaussian 5x5", "gaussian 7x7"]
    for _, config in pairs:
        assert len(config["enhancement"]) == len(ref["enhancement"])
        assert config["segmentation"] == ref["segmentation"]
        assert config["morphology"] == ref["morphology"]
    assert pairs[0][1]["enhancement"][1] == {"op": "mean", "ksize": 3}


def test_flatten_configs_insert_after_contrast_stretch():
    ref = reference_config()
    (_, without), (_, with_flat) = flatten_configs(ref)
    assert without["enhancement"] == ref["enhancement"]
    ops = [op["op"] for op in with_flat["enhancement"]]
    assert ops == ["contrast_stretch", "flatten_background", "gaussian"]
    assert with_flat["enhancement"][1]["ksize"] == 31
