"""Static SVG figures for the report, slides and poster, drawn from data/results/*.csv without plotting libraries.

matplotlib is not installed (docs/overnight/2026-12-06-analysis/OPEN-QUESTIONS.md Q1), so this module writes SVG by
hand. Colors follow the entity: vintage y-1 blue, y orange, 2024 aqua. These are slots 1-3 of the dataviz reference
palette, which pass every check on all pairs. The context arms reuse slots 1-3 under their own legend. The dictionary
baseline is gray. Returns are in bp, and every interval is the 95% block-bootstrap interval of ADR-006.

Usage (from the project root): .venv/bin/python -m pipeline.figures --results data/results --out docs/figures
"""
from __future__ import annotations

import argparse
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

FONT = "system-ui, -apple-system, 'Helvetica Neue', Arial, sans-serif"
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#9a9a9a", "#ffffff"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#7a7a7a"
VINTAGES = {"y-1": (BLUE, "Vintage y−1 (free of look-ahead)"), "y": (ORANGE, "Vintage y (knows the news year)"),
            "2024": (AQUA, "Vintage 2024 (knows every year)")}
ARMS = {"ctx_none": (BLUE, "No context"), "ctx_top5": (ORANGE, "Top-5 related headlines"),
        "ctx_placebo": (AQUA, "Five placebo headlines")}
GAPS = {"t2": (ORANGE, "y − (y−1)"), "t3": (AQUA, "2024 − (y−1)")}
TEST_LABELS = {"t1": "1  Spread of vintage y−1", "t2": "2  Vintage y − vintage y−1", "t3": "3  Vintage 2024 − vintage y−1",
               "t4": "4  Top-5 context − placebo", "t5": "5  Top-5 context − no context",
               "t6": "6  Placebo − no context"}
SET_LABELS = {"all": "All firm-sessions", "no_price_move": "Without price-move headlines",
              "no_list": "Without list headlines", "no_tails": "Without low-price or extreme-move firm-sessions",
              "price_move_only": "Price-move headlines only", "list_only": "List headlines only"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def num(v: float, digits: int = 0) -> str:
    """A number with a true minus sign."""
    s = f"{v:,.{digits}f}"
    return s.replace("-", "−") if not s.lstrip("-").strip("0.,") == "" else s.lstrip("-")


def tick_digits(ticks: list[float]) -> int:
    """Decimals needed to print every tick exactly: 0 for whole numbers, else 1 (steps of 2.5 and the like)."""
    return 0 if all(float(t).is_integer() for t in ticks) else 1


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    """Round tick values covering [lo, hi], about n of them, with steps of 1, 2, 2.5 or 5 times a power of ten."""
    span = hi - lo
    mag = 10 ** math.floor(math.log10(span / n))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if span / (m * mag) <= n)
    start = math.floor(lo / step) * step
    return [round(start + i * step, 10) for i in range(int(math.ceil((hi - start) / step)) + 1)]


@dataclass
class Lin:
    """Linear map from data [d0, d1] to pixels [r0, r1]."""
    d0: float
    d1: float
    r0: float
    r1: float

    def __call__(self, v):
        return self.r0 + (np.asarray(v, dtype=float) - self.d0) * (self.r1 - self.r0) / (self.d1 - self.d0)


@dataclass
class Frame:
    """Plot area in pixels: left, top, right, bottom."""
    x0: float
    y0: float
    x1: float
    y1: float


class Svg:
    def __init__(self, w: int, h: int):
        self.w, self.h, self.items = w, h, []

    def text(self, x, y, s, size=18, fill=INK2, anchor="start", weight=400, rotate=None):
        tr = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate is not None else ""
        self.items.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
                          f'font-weight="{weight}"{tr}>{escape(s)}</text>')

    def line(self, x1, y1, x2, y2, stroke=GRID, width=1.0, opacity=1.0):
        self.items.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
                          f'stroke-width="{width}" stroke-opacity="{opacity}" stroke-linecap="round"/>')

    def polyline(self, xs, ys, stroke, width=2.0, opacity=1.0):
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
        self.items.append(f'<polyline points="{pts}" fill="none" stroke="{stroke}" stroke-width="{width}" '
                          f'stroke-opacity="{opacity}" stroke-linejoin="round" stroke-linecap="round"/>')

    def dot(self, x, y, fill, r=5.0):
        self.items.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{SURFACE}" '
                          f'stroke-width="2"/>')

    def save(self, path: Path) -> None:
        body = "\n".join(self.items)
        path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                        f'viewBox="0 0 {self.w} {self.h}">\n<rect width="{self.w}" height="{self.h}" fill="{SURFACE}"/>'
                        f'\n<g font-family="{FONT}" style="font-variant-numeric: tabular-nums">\n{body}\n</g>\n</svg>\n')


def title(s: Svg, x: float, text: str, sub: str | None = None, y: float = 46) -> None:
    s.text(x, y, text, size=28, fill=INK, weight=600)
    if sub:
        s.text(x, y + 32, sub, size=19)


def legend(s: Svg, x: float, y: float, items: list[tuple[str, str]], size: int = 18) -> None:
    """A row of line-and-dot keys with labels in text ink."""
    for color, label in items:
        s.line(x, y - 6, x + 26, y - 6, color, 2.5)
        s.dot(x + 13, y - 6, color, 4.5)
        s.text(x + 34, y, label, size=size)
        x += 34 + 0.55 * size * len(label) + 34


def y_axis(s: Svg, f: Frame, ys: Lin, ticks: list[float], label: str) -> None:
    digits = tick_digits(ticks)
    for t in ticks:
        y = float(ys(t))
        s.line(f.x0, y, f.x1, y, GRID, 1)
        s.text(f.x0 - 12, y + 6, num(t, digits), anchor="end")
    if ys.d0 < 0 < ys.d1:
        s.line(f.x0, float(ys(0)), f.x1, float(ys(0)), AXIS, 1.5)
    s.text(f.x0 - 78, (f.y0 + f.y1) / 2, label, anchor="middle", rotate=-90)


def x_labels(s: Svg, f: Frame, positions: list[tuple[float, str]], label: str | None) -> None:
    for x, text in positions:
        s.text(x, f.y1 + 30, text, anchor="middle")
    if label:
        s.text((f.x0 + f.x1) / 2, f.y1 + 66, label, anchor="middle")


def y_range(lo: np.ndarray, hi: np.ndarray, pad: float = 0.08) -> tuple[float, float]:
    a, b = float(np.nanmin(lo)), float(np.nanmax(hi))
    a, b = min(a, 0.0), max(b, 0.0)
    m = (b - a) * pad
    return a - m, b + m


def points_with_intervals(s: Svg, xs, means, los, his, color, ys: Lin, connect: bool) -> None:
    xs, m, lo, hi = (np.asarray(v, dtype=float) for v in (xs, means, los, his))
    for x, a, b in zip(xs, lo, hi):
        s.line(x, float(ys(a)), x, float(ys(b)), color, 2.5, 0.45)
    if connect:
        s.polyline(xs, ys(m), color, 2.0, 0.9)
    for x, v in zip(xs, m):
        s.dot(x, float(ys(v)), color)


def category_panel(s: Svg, f: Frame, cats: list, labels: list[str], series: dict[str, tuple[str, pd.DataFrame]],
                   ylabel: str, xlabel: str | None, connect: bool, ylim: tuple[float, float] | None = None) -> None:
    """Points and 95% intervals per category, one dodged series per entry of `series` (color, rows indexed by cat
    with mean, lo, hi)."""
    lo = np.concatenate([d["lo"].to_numpy() for _, d in series.values()])
    hi = np.concatenate([d["hi"].to_numpy() for _, d in series.values()])
    a, b = ylim or y_range(lo, hi)
    ticks = [t for t in nice_ticks(a, b, 6) if a <= t <= b]
    ys = Lin(a, b, f.y1, f.y0)
    y_axis(s, f, ys, ticks, ylabel)
    band = (f.x1 - f.x0) / len(cats)
    centers = [f.x0 + band * (i + 0.5) for i in range(len(cats))]
    x_labels(s, f, list(zip(centers, labels)), xlabel)
    k = len(series)
    for j, (color, d) in enumerate(series.values()):
        off = (j - (k - 1) / 2) * min(band * 0.22, 26)
        d = d.reindex(cats)
        points_with_intervals(s, [c + off for c in centers], d["mean"], d["lo"], d["hi"], color, ys, connect)


def interval_rows(s: Svg, f: Frame, rows: list[dict], xlabel: str, label_x: float) -> None:
    """Forest plot: one row per dict (label, mean, lo, hi, color, strong), a zero line and x ticks in bp."""
    lo = np.array([r["lo"] for r in rows])
    hi = np.array([r["hi"] for r in rows])
    a, b = y_range(lo, hi, 0.06)
    xs = Lin(a, b, f.x0, f.x1)
    ticks = [t for t in nice_ticks(a, b, 7) if a <= t <= b]
    for t in ticks:
        x = float(xs(t))
        s.line(x, f.y0, x, f.y1, GRID, 1)
        s.text(x, f.y1 + 30, num(t, tick_digits(ticks)), anchor="middle")
    s.line(float(xs(0)), f.y0, float(xs(0)), f.y1, AXIS, 1.5)
    s.text((f.x0 + f.x1) / 2, f.y1 + 64, xlabel, anchor="middle")
    step = (f.y1 - f.y0) / len(rows)
    for i, r in enumerate(rows):
        y = f.y0 + step * (i + 0.5)
        if r.get("label"):
            s.text(label_x, y + 6, r["label"], size=19 if r.get("strong") else 17,
                   fill=INK if r.get("strong") else INK2, weight=600 if r.get("strong") else 400)
        if np.isnan(r["mean"]):
            continue
        s.line(float(xs(r["lo"])), y, float(xs(r["hi"])), y, r["color"], 3 if r.get("strong") else 2.5,
               0.45 if r.get("faint") else 0.85)
        s.dot(float(xs(r["mean"])), y, r["color"], 6 if r.get("strong") else 5)
        s.text(f.x1 + 16, y + 6, f"{num(r['mean'], 1)}  [{num(r['lo'], 1)}, {num(r['hi'], 1)}]",
               size=17, fill=INK if r.get("strong") else INK2)


def cumulative_panel(s: Svg, f: Frame, daily: pd.DataFrame, series: dict[str, tuple[str, str]]) -> None:
    """Cumulative sum of daily spreads in % (bp / 100) against the session date, one line per series."""
    t = daily.index.to_numpy(dtype="datetime64[D]").astype(float)
    cum = {k: daily[f"cum_{k}"].to_numpy() / 100 for k in series}
    a, b = y_range(np.concatenate(list(cum.values())), np.concatenate(list(cum.values())), 0.05)
    ys = Lin(a, b, f.y1, f.y0)
    y_axis(s, f, ys, [v for v in nice_ticks(a, b, 6) if a <= v <= b], "Cumulative spread (%)")
    xs = Lin(t.min(), t.max(), f.x0, f.x1)
    years = range(pd.Timestamp(t.min(), unit="D").year, pd.Timestamp(t.max(), unit="D").year + 1)
    x_labels(s, f, [(float(xs(np.datetime64(f"{y}-07-01", "D").astype(float))), str(y)) for y in years], None)
    for y in years[1:]:
        x = float(xs(np.datetime64(f"{y}-01-01", "D").astype(float)))
        s.line(x, f.y0, x, f.y1, GRID, 1)
    for k, (color, _) in series.items():
        s.polyline(xs(t), ys(cum[k]), color, 2.0, 0.95)


def _rows(df: pd.DataFrame, key: str) -> pd.DataFrame:
    return df.set_index(key)[["mean", "lo", "hi"]]


def fig_deciles(a: pd.DataFrame, out: Path, set_name: str = "all", series=VINTAGES, name="fig1_deciles",
                head="Next-session excess return by news decile") -> None:
    s = Svg(1600, 900)
    f = Frame(130, 170, 1560, 760)
    title(s, f.x0, head, "Mean over sessions, bp over SPY's same-session return; bars are 95% intervals")
    legend(s, f.x0, 128, [(c, lab) for c, lab in series.values()])
    d = a[(a["set"] == set_name) & a["stat"].str.fullmatch(r"D\d+")].copy()
    d["k"] = d["stat"].str[1:].astype(int)
    cat_panel = {k: (c, _rows(d[d["contrast"] == k], "k")) for k, (c, _) in series.items()}
    category_panel(s, f, list(range(1, 11)), [str(i) for i in range(1, 11)], cat_panel,
                   "Excess return (bp)", "News decile within the session (1 = worst news, 10 = best)", True)
    s.save(out / f"{name}.svg")


def fig_cumulative(daily: pd.DataFrame, a: pd.DataFrame, out: Path, series=VINTAGES, name="fig2_cumulative",
                   head="Daily spread, decile 10 minus decile 1, summed over 2014–2023") -> None:
    s = Svg(1600, 900)
    f = Frame(130, 170, 1560, 780)
    sp = a[(a["set"] == "all") & (a["stat"] == "spread")].set_index("contrast")
    title(s, f.x0, head, "Cumulative sum of daily spreads in % (not compounded); legend: mean daily spread, bp")
    legend(s, f.x0, 128, [(c, f"{lab}: {num(sp.loc[k, 'mean'], 1)}") for k, (c, lab) in series.items()])
    cumulative_panel(s, f, daily, series)
    s.save(out / f"{name}.svg")


def fig_tests(tests: pd.DataFrame, out: Path) -> None:
    core = tests[tests["set"] == "all"].set_index("stat")
    s = Svg(1600, 760)
    f = Frame(560, 130, 1280, 640)
    title(s, 40, "The six tests fixed before returns were joined",
          "Mean over 2,507 sessions, bp; a test holds when its 95% interval excludes zero")
    rows = [{"label": TEST_LABELS[t], "mean": core.loc[t, "mean"], "lo": core.loc[t, "lo"], "hi": core.loc[t, "hi"],
             "color": INK, "strong": True} for t in TEST_LABELS]
    interval_rows(s, f, rows, "Spread or difference of spreads (bp)", 40)
    s.save(out / "fig3a_tests.svg")

    s = Svg(1600, 1500)
    f = Frame(700, 130, 1290, 1390)
    title(s, 40, "The six tests in every large comparison set",
          "All firm-sessions in bold; the other sets are described, not tested (ADR-006)")
    rows = []
    for t in TEST_LABELS:
        for k in ("all", "no_price_move", "no_list", "no_tails"):
            r = tests[(tests["set"] == k) & (tests["stat"] == t)].iloc[0]
            rows.append({"label": TEST_LABELS[t] if k == "all" else "      " + SET_LABELS[k], "mean": r["mean"],
                         "lo": r["lo"], "hi": r["hi"], "color": INK if k == "all" else GRAY, "strong": k == "all",
                         "faint": k != "all"})
    interval_rows(s, f, rows, "Spread or difference of spreads (bp)", 40)
    s.save(out / "fig3b_tests_by_set.svg")


def fig_by_year(c: pd.DataFrame, out: Path) -> None:
    years = sorted(c["year"].unique())
    s = Svg(1600, 1300)
    title(s, 130, "By year (Panel C)", "Mean over the sessions of each year, bp; bars are 95% intervals")
    legend(s, 130, 128, [(col, lab) for col, lab in VINTAGES.values()])
    f = Frame(130, 170, 1560, 640)
    sp = c[c["stat"] == "spread"]
    category_panel(s, f, years, [str(y) for y in years],
                   {k: (col, _rows(sp[sp["contrast"] == k], "year")) for k, (col, _) in VINTAGES.items()},
                   "Spread D10 − D1 (bp)", None, False)
    s.text(130, 740, "Gaps to vintage y−1, differenced within each session", size=24, fill=INK, weight=600)
    legend(s, 130, 780, [(col, lab) for col, lab in GAPS.values()])
    f = Frame(130, 810, 1560, 1200)
    g = c[c["contrast"].isna()]
    category_panel(s, f, years, [str(y) for y in years],
                   {k: (col, _rows(g[g["stat"] == k], "year")) for k, (col, _) in GAPS.items()},
                   "Gap (bp)", "Year of the session", False)
    s.save(out / "fig4_by_year.svg")


def fig_by_month(d: pd.DataFrame, out: Path) -> None:
    s = Svg(1600, 900)
    f = Frame(130, 170, 1560, 760)
    title(s, f.x0, "Gaps to vintage y−1 by calendar month (Panel D)",
          "Sessions of 2014–2023 pooled by month, bp; bars are 95% intervals")
    legend(s, f.x0, 128, [(col, lab) for col, lab in GAPS.values()])
    g = d[d["contrast"].isna()]
    category_panel(s, f, list(range(1, 13)), MONTHS,
                   {k: (col, _rows(g[g["stat"] == k], "month")) for k, (col, _) in GAPS.items()},
                   "Gap (bp)", "Calendar month of the session", False)
    s.save(out / "fig5_by_month.svg")


def fig_sets(a: pd.DataFrame, out: Path) -> None:
    s = Svg(1600, 1300)
    title(s, 120, "Decile curves in each large comparison set", "Mean excess return, bp; bars are 95% intervals")
    legend(s, 120, 128, [(col, lab) for col, lab in VINTAGES.values()])
    d = a[a["stat"].str.fullmatch(r"D\d+")].copy()
    d["k"] = d["stat"].str[1:].astype(int)
    lims = y_range(d.loc[d["contrast"].isin(VINTAGES), "lo"], d.loc[d["contrast"].isin(VINTAGES), "hi"])
    for i, k in enumerate(("all", "no_price_move", "no_list", "no_tails")):
        x0, y0 = 120 + (i % 2) * 750, 200 + (i // 2) * 540
        f = Frame(x0, y0 + 30, x0 + 640, y0 + 420)
        s.text(x0, y0, SET_LABELS[k], size=21, fill=INK, weight=600)
        dk = d[d["set"] == k]
        category_panel(s, f, list(range(1, 11)), [str(j) for j in range(1, 11)],
                       {c: (col, _rows(dk[dk["contrast"] == c], "k")) for c, (col, _) in VINTAGES.items()},
                       "bp", "News decile", True, ylim=lims)
    s.save(out / "fig7_sets.svg")


def fig_lm(lm: pd.DataFrame, out: Path) -> None:
    r = lm.set_index("stat")
    s = Svg(1600, 900)
    title(s, 40, "Dictionary baseline: Loughran–McDonald lists as of the end of 2013",
          "Mean over 2,507 sessions, bp; bars are 95% intervals (ADR-007)")
    f = Frame(470, 150, 1270, 420)
    s.text(40, 140, "Firm-sessions grouped by the sign of their dictionary tone", size=21, fill=INK, weight=600)
    interval_rows(s, f, [{"label": lab, "mean": r.loc[k, "mean"], "lo": r.loc[k, "lo"], "hi": r.loc[k, "hi"],
                          "color": GRAY, "strong": False}
                         for k, lab in (("neg", "Negative tone"), ("none", "No list word or balanced"),
                                        ("pos", "Positive tone"))], "Excess return (bp)", 40)
    f = Frame(470, 560, 1270, 800)
    s.text(40, 545, "Spreads at the same breadth in each session", size=21, fill=INK, weight=600)
    interval_rows(s, f, [{"label": "Dictionary: positive − negative", "mean": r.loc["spread", "mean"],
                          "lo": r.loc["spread", "lo"], "hi": r.loc["spread", "hi"], "color": GRAY, "strong": False},
                         {"label": "Vintage y−1, same number of firms", "mean": r.loc["matched", "mean"],
                          "lo": r.loc["matched", "lo"], "hi": r.loc["matched", "hi"], "color": BLUE, "strong": False},
                         {"label": "Difference, LLM − dictionary", "mean": r.loc["diff", "mean"],
                          "lo": r.loc["diff", "lo"], "hi": r.loc["diff", "hi"], "color": INK, "strong": True}],
                  "Spread (bp)", 40)
    s.save(out / "fig8_lm.svg")


def fig_small_sets(small: pd.DataFrame, out: Path) -> None:
    s = Svg(1600, 700)
    f = Frame(560, 130, 1280, 580)
    title(s, 40, "Small sets: upper half minus lower half of each session",
          "Sessions with at least 10 firm-sessions in the set, bp; compared only between vintages (ADR-006)")
    rows = []
    for k in ("price_move_only", "list_only"):
        rows.append({"label": SET_LABELS[k], "mean": np.nan, "lo": np.nan, "hi": np.nan, "color": INK, "strong": True})
        for c, (col, lab) in VINTAGES.items():
            r = small[(small["set"] == k) & (small["contrast"] == c)].iloc[0]
            rows.append({"label": "      " + lab, "mean": r["mean"], "lo": r["lo"], "hi": r["hi"], "color": col})
    interval_rows(s, f, rows, "Half-spread (bp)", 40)
    s.save(out / "fig9_small_sets.svg")


def to_png(svg: Path, scale: int = 2) -> Path | None:
    """SVG -> PNG at `scale` times its size, rasterized by macOS sips (CoreSVG) from a copy whose width and height are
    scaled, so the PNG is drawn at full resolution rather than enlarged. None where sips is missing."""
    if not shutil.which("sips"):
        return None
    text = svg.read_text()
    w, h = (int(float(v)) for v in text.split('viewBox="0 0 ')[1].split('"')[0].split())
    tmp, png = svg.with_name(svg.stem + ".scaled.svg"), svg.with_suffix(".png")
    tmp.write_text(text.replace(f'width="{w}" height="{h}"', f'width="{w * scale}" height="{h * scale}"', 1))
    try:
        subprocess.run(["sips", "-s", "format", "png", str(tmp), "--out", str(png)], check=True, capture_output=True)
    finally:
        tmp.unlink()
    return png


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=Path("data/results"))
    p.add_argument("--out", type=Path, default=Path("docs/figures"))
    p.add_argument("--no-png", action="store_true")
    a = p.parse_args()
    r = a.results
    a.out.mkdir(parents=True, exist_ok=True)
    panel_a = pd.read_csv(r / "panel_a.csv")
    daily = pd.read_csv(r / "panel_b.csv", index_col="session", parse_dates=["session"])
    fig_deciles(panel_a, a.out)
    fig_cumulative(daily, panel_a, a.out)
    fig_tests(pd.read_csv(r / "tests.csv"), a.out)
    fig_by_year(pd.read_csv(r / "panel_c.csv"), a.out)
    fig_by_month(pd.read_csv(r / "panel_d.csv"), a.out)
    fig_deciles(panel_a, a.out, series=ARMS, name="fig6a_context_deciles",
                head="Context arm: next-session excess return by news decile")
    fig_cumulative(daily, panel_a, a.out, series=ARMS, name="fig6b_context_cumulative",
                   head="Context arm: daily spread, decile 10 minus decile 1, summed")
    fig_sets(panel_a, a.out)
    fig_lm(pd.read_csv(r / "lm.csv"), a.out)
    fig_small_sets(pd.read_csv(r / "small_sets.csv"), a.out)
    svgs = sorted(a.out.glob("*.svg"))
    pngs = [] if a.no_png else [to_png(svg) for svg in svgs]
    print(f"{len(svgs)} SVG and {sum(p is not None for p in pngs)} PNG figures -> {a.out}")


if __name__ == "__main__":
    main()
