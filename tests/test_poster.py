"""Unit tests for pipeline.poster (the M2 poster). Run: .venv/bin/python -m pytest -q tests"""
import re

import matplotlib.pyplot as plt
import pytest
from PIL import Image

from pipeline import poster
from test_slides import EXAMPLE, fake_numbers


def test_flow_stacks_each_block_below_the_last():
    fig = plt.figure(figsize=(poster.PW, poster.PH), dpi=100)
    fl = poster.Flow(fig, poster.canvas(fig), "left", top=20.0)
    fl.text("A short line.", gap=0.0)
    one = fl.y
    fl.text("A paragraph long enough to wrap onto several lines in an eleven-inch column of the poster, so that "
            "the flow has to move down by more than one line before the next block may start.", gap=0.0)
    line = 20.0 - one
    assert 0 < line < 1
    assert fl.y < one - 2 * line  # the paragraph took several lines, and the flow moved past all of them
    plt.close(fig)


def test_build_writes_a_40_by_27_inch_pdf_and_a_250_ppi_png(tmp_path):
    pdf, png = poster.build(fake_numbers(), EXAMPLE, None, tmp_path)
    assert re.search(rb"/MediaBox \[\s*0 0 2880 1944\s*\]", pdf.read_bytes())
    im = Image.open(png)
    assert im.size == (10000, 6750) and im.mode == "RGB" and round(im.info["dpi"][0]) == poster.PPI
    assert png.stat().st_size < poster.MAX_MB * 1e6


def test_build_refuses_a_png_over_the_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(poster, "MAX_MB", 0.01)
    with pytest.raises(ValueError, match="the limit is"):
        poster.build(fake_numbers(), EXAMPLE, None, tmp_path)
