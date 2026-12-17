import numpy as np
from PIL import Image

from src.qualitative_figure import make_figure

XML = """<annotation><object><name>crack</name><bndbox>
<xmin>10</xmin><ymin>10</ymin><xmax>30</xmax><ymax>30</ymax></bndbox></object></annotation>"""


def test_make_figure_writes_png(tmp_path):
    image = np.full((64, 64), 200, np.uint8)
    image[10:31, 10:31] = 20
    Image.fromarray(image).save(tmp_path / "img1.jpg")
    (tmp_path / "img1.xml").write_text(XML)
    config = {"segmentation": {"method": "global", "threshold": 100, "dark_objects": True}}
    out = tmp_path / "fig.png"
    ious = make_figure(config, tmp_path, tmp_path, ["img1"], out)
    assert out.exists()
    assert len(ious) == 1 and 0.0 <= ious[0] <= 1.0
