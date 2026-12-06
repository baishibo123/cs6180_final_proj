"""Unit tests for pipeline.figures. Run: .venv/bin/python -m pytest -q tests"""
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pytest

from pipeline import figures
from pipeline.figures import nice_ticks, num, tick_digits

RESULTS = Path(__file__).resolve().parents[1] / "data" / "results"


def test_nice_ticks_cover_the_range_in_round_steps():
    t = nice_ticks(-15.4, 2.3, 6)
    assert t[0] <= -15.4 and t[-1] >= 2.3
    assert len({round(b - a, 9) for a, b in zip(t, t[1:])}) == 1
    assert t == [-20, -15, -10, -5, 0, 5]


def test_number_format_uses_a_true_minus_and_never_a_negative_zero():
    assert num(-1.26, 1) == "−1.3" and num(-0.04, 1) == "0.0" and num(1234.5, 0) == "1,234"
    assert tick_digits([0, 2.5, 5]) == 1 and tick_digits([-10, 0, 10]) == 0


@pytest.mark.skipif(not (RESULTS / "tests.csv").exists(), reason="results not on disk")
def test_every_figure_is_well_formed_svg(tmp_path):
    a = pd.read_csv(RESULTS / "panel_a.csv")
    daily = pd.read_csv(RESULTS / "panel_b.csv", index_col="session", parse_dates=["session"])
    figures.fig_deciles(a, tmp_path)
    figures.fig_cumulative(daily, a, tmp_path)
    figures.fig_tests(pd.read_csv(RESULTS / "tests.csv"), tmp_path)
    figures.fig_by_year(pd.read_csv(RESULTS / "panel_c.csv"), tmp_path)
    figures.fig_by_month(pd.read_csv(RESULTS / "panel_d.csv"), tmp_path)
    figures.fig_sets(a, tmp_path)
    figures.fig_lm(pd.read_csv(RESULTS / "lm.csv"), tmp_path)
    figures.fig_small_sets(pd.read_csv(RESULTS / "small_sets.csv"), tmp_path)
    svgs = sorted(tmp_path.glob("*.svg"))
    assert len(svgs) == 9
    for svg in svgs:
        root = ET.parse(svg).getroot()
        assert root.tag.endswith("svg") and root.get("viewBox")
