"""Unit tests for pipeline.slides (the M2 deck). Run: .venv/bin/python -m pytest -q tests"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from pipeline import slides

ROOT = Path(__file__).resolve().parents[1]
RESULTS, DIND = ROOT / "data" / "results", ROOT / "data" / "exposure" / "dind.csv"
EXAMPLE = slides.Example("BA", "Boeing", "2019-03-11", "China orders its airlines to suspend use of Boeing 737 MAX 8 "
                         "aircraft", {"y-1": -0.76, "y": -0.91, "2024": -0.93})


def fake_numbers() -> slides.Numbers:
    """Numbers shaped like the real ones, for which every claim of the script holds."""
    days = pd.bdate_range("2014-01-02", "2023-12-29")
    daily = pd.DataFrame({k: np.full(len(days), 9.0) for k in ("y-1", "y", "2024")}, index=days)
    daily.loc[daily.index.year >= 2022, "y-1"] = 60.0
    for k in ("y-1", "y", "2024"):
        daily[f"cum_{k}"] = daily[k].cumsum()
    deciles = pd.DataFrame({"mean": np.r_[-11.0, np.linspace(-7, -2, 9)]}, index=range(1, 11))
    deciles["lo"], deciles["hi"] = deciles["mean"] - 4, deciles["mean"] + 4
    by_year = pd.DataFrame({"mean": [3.0] * 8 + [27.0, 37.0]}, index=range(2014, 2024))
    by_year["lo"], by_year["hi"] = by_year["mean"] - 10, by_year["mean"] + 10
    lm = pd.DataFrame({"mean": [-11.1, -4.2, -4.0, 7.1, 8.1, 1.0], "lo": [-15, -6.5, -7, 3.2, 4.3, -3.1],
                       "hi": [-7.4, -2.2, -1, 10.8, 11.6, 5.2]}, index=["neg", "none", "pos", "spread", "matched",
                                                                       "diff"])
    tests = {"t1": (9.1, 4.3, 13.9), "t2": (-1.2, -4.2, 1.9), "t3": (-0.1, -2.6, 2.4), "t4": (-1.0, -3.8, 1.8),
             "t5": (-2.1, -4.8, 0.6), "t6": (-1.1, -3.4, 1.3)}
    late = daily.index.year >= 2022
    return slides.Numbers(tests=tests, spread={"y-1": 9.1, "y": 7.9, "2024": 9.0}, deciles=deciles, daily=daily,
                          by_year=by_year, lm=lm, exposure={"y": 0.029, "2024": 0.049}, sessions=len(days),
                          late_days=float(late.mean()),
                          late_sum=float(daily.loc[late, "y-1"].sum() / daily["y-1"].sum()))


def test_wrap_keeps_lines_within_width_and_no_break_spaces_together():
    formula = "s = P(good) − P(bad)".replace(" ", " ")
    lines = slides.wrap(f"firm-days, each with the mean score of {formula} over its headlines", 2.0, 14)
    assert any(formula in line for line in lines)
    assert all(slides.text_width(line, 14) <= 2.0 for line in lines if " " in line)


def test_check_claims_passes_and_names_a_sentence_that_no_longer_holds():
    n = fake_numbers()
    slides.check_claims(n)
    n.tests["t2"] = (3.0, 1.0, 5.0)
    with pytest.raises(ValueError, match="t2 now excludes zero"):
        slides.check_claims(n)


def test_narration_fits_the_four_minute_limit_with_margin():
    texts = slides.narration(fake_numbers(), EXAMPLE)
    assert len(texts) == len(slides.SLIDES)
    assert sum(len(t.split()) for t in texts) / slides.WPM <= 3.75


def test_circle_crop_is_transparent_outside_the_circle(tmp_path):
    src = tmp_path / "face.png"
    Image.new("RGB", (100, 120), (200, 30, 30)).save(src)
    rgba = slides.circle_crop(src, px=64)
    assert rgba.shape == (64, 64, 4)
    assert rgba[0, 0, 3] == 0 and rgba[32, 32, 3] == 255


def test_cam_intrusions_sees_text_in_the_webcam_corner():
    slides.style()
    fig = plt.figure(figsize=(slides.W, slides.H))
    cv = slides.canvas(fig)
    slides.put(cv, slides.X0, 6.0, "clear of the corner", 14)
    assert slides.cam_intrusions(fig) == []
    slides.put(cv, slides.W - 1.0, 0.8, "in the corner", 14)
    assert slides.cam_intrusions(fig) == ["text 'in the corner'"]
    plt.close(fig)


def test_build_writes_nine_pages_pngs_and_the_script(tmp_path):
    paths = slides.build(fake_numbers(), EXAMPLE, None, tmp_path)
    pdf = (tmp_path / "slides.pdf").read_bytes()
    assert len(re.findall(rb"/Type /Page\b(?!s)", pdf)) == len(slides.SLIDES)
    pngs = sorted((tmp_path / "png").glob("slide_*.png"))
    assert len(pngs) == len(slides.SLIDES) and Image.open(pngs[0]).size == (1920, 1080)
    assert paths[-1].read_text().startswith("# M2 narration script")


@pytest.mark.skipif(not ((RESULTS / "tests.csv").exists() and DIND.exists()), reason="results not on disk")
def test_real_numbers_load_and_every_claim_holds():
    n = slides.load_numbers(RESULTS, DIND)
    slides.check_claims(n)
    assert n.sessions == len(n.daily) and set(n.deciles.index) == set(range(1, 11))
    assert 0 < n.late_days < n.late_sum < 1
