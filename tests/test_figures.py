"""Unit tests for pipeline.figures (matplotlib). Run: .venv/bin/python -m pytest -q tests"""
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from pipeline import figures

RESULTS = Path(__file__).resolve().parents[1] / "data" / "results"


def test_save_writes_svg_pdf_and_png(tmp_path):
    figures.style()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, -1])
    paths = figures.save(fig, tmp_path, "probe")
    assert [p.suffix for p in paths] == [".svg", ".pdf", ".png"] and all(p.stat().st_size > 0 for p in paths)
    assert ET.parse(tmp_path / "probe.svg").getroot().tag.endswith("svg")


def test_forest_skips_header_rows_and_prints_true_minus_signs(tmp_path):
    figures.style()
    fig, ax = plt.subplots()
    figures.forest(ax, [{"label": "group", "mean": float("nan"), "lo": float("nan"), "hi": float("nan"),
                         "color": figures.INK, "strong": True},
                        {"label": "row", "mean": -1.25, "lo": -3.0, "hi": 0.5, "color": figures.BLUE}], "bp")
    texts = [t.get_text() for t in ax.texts]
    assert texts == ["−1.2  [−3.0, 0.5]"]
    plt.close(fig)


@pytest.mark.skipif(not (RESULTS / "tests.csv").exists(), reason="results not on disk")
def test_every_figure_is_written_in_three_formats(tmp_path):
    figures.style()
    a = pd.read_csv(RESULTS / "panel_a.csv")
    daily = pd.read_csv(RESULTS / "panel_b.csv", index_col="session", parse_dates=["session"])
    paths = (figures.fig_deciles(a, tmp_path) + figures.fig_cumulative(daily, a, tmp_path)
             + figures.fig_tests(pd.read_csv(RESULTS / "tests.csv"), tmp_path)
             + figures.fig_by_year(pd.read_csv(RESULTS / "panel_c.csv"), tmp_path)
             + figures.fig_by_month(pd.read_csv(RESULTS / "panel_d.csv"), tmp_path)
             + figures.fig_sets(a, tmp_path) + figures.fig_lm(pd.read_csv(RESULTS / "lm.csv"), tmp_path)
             + figures.fig_small_sets(pd.read_csv(RESULTS / "small_sets.csv"), tmp_path))
    assert len(paths) == 9 * 3
    for svg in tmp_path.glob("*.svg"):
        assert ET.parse(svg).getroot().get("viewBox")
