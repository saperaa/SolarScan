from src.failure_analysis import area_bin, summarise


def test_area_bin_uses_fraction_of_image():
    assert area_bin((0, 0, 9, 9), (100, 100)) == "1-5%"      # 100 px of 10,000
    assert area_bin((0, 0, 4, 4), (100, 100)) == "0-1%"      # 25 px
    assert area_bin((0, 0, 99, 99), (100, 100)) == "20-100%"


def test_summarise_counts_hits_per_class_and_area():
    results = [{"records": [("crack", "0-1%", True), ("crack", "0-1%", False)]},
               {"records": [("finger", "1-5%", False)]}]
    by_class, by_area = summarise(results)
    assert by_class == {"crack": [1, 2], "finger": [0, 1]}
    assert by_area == {"0-1%": [1, 2], "1-5%": [0, 1]}
