"""The M2 poster: one 40 x 27 in landscape page, drawn with matplotlib in the slides' visual language.

The course asks for a PNG or JPG of at least 250 PPI under 15 MB, and for a PDF. This writes poster.pdf (vector) and
poster.png (10000 x 6750 px). Numbers come from the tables the slides read (pipeline.slides.load_numbers), and the
build stops when a stated claim no longer holds (check_claims) or the PNG is too large.

Three columns: the question and design on the left, the results in the centre, where the signal comes from, the
caveats and the plan on the right. A `Flow` stacks each column's blocks by measuring what it has drawn.

Usage (from the project root):
  .venv/bin/python -m pipeline.poster --headshot deliverables/headshot.webp --out deliverables/m2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from pipeline.figures import AQUA, AXIS, BLUE, GRAY, GRID, INK, INK2, ORANGE, forest, style, zero_line  # noqa: E402
from pipeline.slides import (GOLDEN, N_FIRM_DAYS, N_HEADLINES, N_PROMPTS, TEAM, VINTAGES, Example,  # noqa: E402
                             Numbers, canvas, card, check_claims, ci, circle_crop, example_scores, interval_points,
                             load_numbers, num, put, text_width, upper_share, wrap)

PW, PH = 40.0, 27.0                 # page, inches (landscape)
PPI, MAX_MB = 250, 15.0             # course requirements for the PNG
MARGIN, GUTTER = 0.9, 0.8
COLS = {"left": (MARGIN, 11.2), "centre": (MARGIN + 11.2 + GUTTER, 14.2),
        "right": (MARGIN + 11.2 + GUTTER + 14.2 + GUTTER, 11.2)}
BODY, SMALL, HEAD, KICK = 24, 21, 34, 20   # body, secondary, section headline and kicker text, pt
RC = {"xtick.labelsize": 21, "ytick.labelsize": 21, "axes.labelsize": 22, "legend.fontsize": 22,
      "axes.linewidth": 1.6, "grid.linewidth": 1.4, "xtick.major.width": 1.6, "ytick.major.width": 1.6,
      "xtick.major.size": 8, "ytick.major.size": 8}
REFS = ("Lopez-Lira & Tang (2023), arXiv:2304.07619  ·  Lopez-Lira, Tang & Zhu (2025), arXiv:2504.14765  ·  "
        "He, Lv, Manela & Wu (2025), arXiv:2502.21206  ·  DatedGPT, arXiv:2603.11838  ·  FNSPID: Dong et al. (2024), "
        "arXiv:2402.06698  ·  Loughran–McDonald Master Dictionary (SRAF)  ·  "
        "Code: github.com/baishibo123/cs6180_final_proj")


class Flow:
    """Stacks blocks down one column. Each drawn text is measured, so the next block starts just below it."""

    def __init__(self, fig, cv, col: str, top: float):
        self.fig, self.cv = fig, cv
        self.x, self.w = COLS[col]
        self.y = top
        self.r = fig.canvas.get_renderer()

    def bottom(self, artist) -> float:
        return artist.get_window_extent(self.r).y0 / self.fig.dpi

    def text(self, s, size=BODY, color=INK, weight="normal", gap=0.18, spacing=1.26, indent=0.0, width=None):
        lines = wrap(s, (width or self.w) - indent, size, weight)
        t = put(self.cv, self.x + indent, self.y, "\n".join(lines), size, color, weight, linespacing=spacing)
        self.y = self.bottom(t) - gap
        return t

    def bullets(self, items, size=BODY, gap=0.16, color=INK):
        for item in items:
            put(self.cv, self.x, self.y, "•", size, INK2)
            self.text(item, size, color, indent=0.4, gap=gap)

    def section(self, kicker: str, headline: str):
        self.text(kicker, KICK, INK2, "bold", gap=0.1)
        self.text(headline, HEAD, INK, "bold", spacing=1.08, gap=0.26)

    def axes(self, h: float, left: float = 1.5, right: float = 0.0, below: float = 0.95, x=None, w=None):
        """An axes h inches tall whose plot area starts `left` inches into the column; tick and axis labels take
        `below` inches under it. Returns the axes and moves the flow below its labels."""
        x0 = (self.x if x is None else x) + left
        width = (self.w if w is None else w) - left - right
        ax = self.fig.add_axes([x0 / PW, (self.y - h) / PH, width / PW, h / PH])
        self.y -= h + below
        return ax

    def space(self, h: float):
        self.y -= h


# ---------------------------------------------------------------------------------------------------------- blocks

def banner(fig, cv, headshot: Path | None) -> float:
    """Title, subtitle, author line and headshot; returns the y where the columns start."""
    d = 3.1
    cx, cy = PW - MARGIN - d / 2, PH - 0.5 - d / 2
    room = cx - d / 2 - 0.6 - MARGIN
    title = "Did the LLM read the news, or remember the future?"
    size = next(s for s in range(92, 40, -2) if text_width(title, s, "bold") <= room)
    put(cv, MARGIN, PH - 0.55, f"CS6180 FINAL PROJECT  ·  M2 PROGRESS POSTER  ·  TEAM #{TEAM}", 22, INK2, "bold")
    put(cv, MARGIN, PH - 1.0, title, size, INK, "bold")
    put(cv, MARGIN, PH - 2.45, "Measuring look-ahead bias in LLM-based stock return prediction from news headlines",
        34, INK2)
    put(cv, MARGIN, PH - 3.2, f"Shibo Bai  ·  Team #{TEAM}", 29, INK, "bold")
    ax = fig.add_axes([(cx - d / 2) / PW, (cy - d / 2) / PH, d / PW, d / PH])
    ax.axis("off")
    if headshot and Path(headshot).exists():
        ax.imshow(circle_crop(Path(headshot), px=1100))
    else:
        ax.add_patch(Circle((0.5, 0.5), 0.5, transform=ax.transAxes, fc=GRID, ec="none"))
    ax.add_patch(Circle((0.5, 0.5), 0.5, transform=ax.transAxes, fc="none", ec=GRID, lw=5))
    rule = PH - 3.95
    cv.plot([MARGIN, PW - MARGIN], [rule, rule], color=INK, lw=3)
    return rule - 0.4


def question(fl: Flow):
    fl.section("THE QUESTION", "Back-tests on old news may measure memory")
    fl.text("LLM scores on news headlines predict next-day stock returns (Lopez-Lira & Tang, 2023). But on old news "
            "the model may already have read what happened next (Lopez-Lira, Tang & Zhu, 2025); others find the "
            "bias modest (He et al., 2025). The answer matters to anyone back-testing an LLM on historical text.",
            gap=0.28)
    top = fl.y
    t = put(fl.cv, fl.x + 0.3, top - 0.22, "\n".join(wrap(
        "How much of an LLM's power to predict next-day returns from headlines is look-ahead bias?",
        fl.w - 0.6, 26, "bold")), 26, INK, "bold", linespacing=1.2)
    low = fl.bottom(t) - 0.22
    card(fl.cv, fl.x, low, fl.w, top - low)
    fl.y = low - 0.5


def design(fl: Flow, ex: Example):
    cv = fl.cv
    fl.section("THE DESIGN", "Only the training cutoff changes")
    fl.text("DatedGPT-instruct: 12 yearly vintages (2013–2024) of one 1.3B model, each trained only on text up to "
            "its year. It answers whether a headline is good, bad or neutral for the stock; the score is "
            "s = P(good) − P(bad).".replace("s = P(good) − P(bad)", "s\u00a0=\u00a0P(good)\u00a0−\u00a0P(bad)"),
            gap=0.26)
    day = pd.Timestamp(ex.date)
    fl.text(f"EXAMPLE  ·  {ex.company} ({ex.ticker}), {day:%B} {day.day}, {day.year}", 19, INK2, "bold", gap=0.08)
    fl.text(f"“{ex.headline}”", 25, INK, gap=0.35)
    lo, hi = 2012.6, 2025.4
    lab, score = 3.6, 1.3
    bx, bw = fl.x + lab, fl.w - lab - score
    xs = lambda yr: bx + (yr - lo) / (hi - lo) * bw  # noqa: E731
    yr = day.year
    rows = [("y-1", f"Vintage {yr - 1} (y−1)", f"cannot know {yr}", yr - 1),
            ("y", f"Vintage {yr} (y)", "has read the news year", yr),
            ("2024", "Vintage 2024", "has read every year", 2024)]
    put(cv, fl.x + fl.w, fl.y, "Score s", 19, INK2, "bold", ha="right")
    y = fl.y - 0.68
    first = y
    for key, name, desc, end in rows:
        put(cv, fl.x, y + 0.17, name, 22, INK, "bold", va="center")
        put(cv, fl.x, y - 0.21, desc, 18, INK2, va="center")
        cv.add_patch(Rectangle((xs(lo), y - 0.18), xs(end + 1) - xs(lo), 0.36, fc=VINTAGES[key][0], ec="none"))
        put(cv, fl.x + fl.w, y, num(ex.scores[key], 2), 27, INK, "bold", ha="right", va="center")
        y -= 0.84
    axis_y = y + 0.36
    hx = xs(yr + (day.day_of_year - 1) / 365)
    cv.plot([hx] * 2, [axis_y, first + 0.5], color=INK, lw=2.2, ls=(0, (5, 4)))
    put(cv, hx, first + 0.55, "headline", 18, INK, "bold", ha="center", va="bottom")
    cv.plot([xs(lo), xs(hi)], [axis_y] * 2, color=AXIS, lw=2)
    for t in range(2014, 2025, 2):
        cv.plot([xs(t)] * 2, [axis_y - 0.08, axis_y + 0.08], color=AXIS, lw=2)
        put(cv, xs(t), axis_y - 0.14, str(t), 17, INK2, ha="center")
    fl.y = axis_y - 0.62
    fl.text("Look-ahead premium = spread(y or 2024) − spread(y−1), on the same firms and days", 22, INK, "bold",
            gap=0.5)


def built(fl: Flow, n: Numbers):
    fl.section("WHAT IS BUILT", "Built and run end to end")
    nb = " "
    rows = [(f"{N_HEADLINES:,}", "FNSPID headlines, 2014–2023, after cleaning"),
            (N_PROMPTS, f"prompts on one Colab GPU session (3 vintages and the context arm); fp16, largest gap "
                        f"{GOLDEN} to a full-precision check"),
            (f"{N_FIRM_DAYS:,}", "firm-days, each with the mean " + "s = P(good) − P(bad)".replace(" ", nb)),
            (f"{n.sessions:,}", "trading days; firms ranked into deciles within each day"),
            ("6", "tests; next-day open-to-close return minus SPY; block bootstrap, 21-day blocks")]
    for big, desc in rows:
        a = put(fl.cv, fl.x, fl.y + 0.03, big, 27, INK, "bold")
        b = put(fl.cv, fl.x + 2.85, fl.y, "\n".join(wrap(desc, fl.w - 2.85, 19)), 19, INK, linespacing=1.22)
        fl.y = min(fl.bottom(a), fl.bottom(b)) - 0.22


def glance(fl: Flow, n: Numbers):
    t = n.tests
    lm = n.lm
    fl.text(f"RESULTS AT A GLANCE  ·  mean over {n.sessions:,} trading days, bp = 0.01%, [95% interval]", KICK,
            INK2, "bold", gap=0.2)
    items = [(BLUE, "VINTAGE y−1", f"{num(t['t1'][0])} bp", "a day: best- minus worst-news decile", t["t1"]),
             (ORANGE, "VINTAGE y", f"{num(t['t2'][0])} bp", "gap to y−1: knowing the news year", t["t2"]),
             (AQUA, "VINTAGE 2024", f"{num(t['t3'][0])} bp", "gap to y−1: knowing every year", t["t3"]),
             (GRAY, "VS. WORD LIST", f"{num(lm.loc['diff', 'mean'], sign=True)} bp",
              "LLM − 2013 word list, same number of firms", tuple(lm.loc["diff", ["mean", "lo", "hi"]]))]
    gap = 0.3
    tw, th = (fl.w - 3 * gap) / 4, 2.85
    for i, (col, head, big, label, (_, lo, hi)) in enumerate(items):
        x = fl.x + i * (tw + gap)
        card(fl.cv, x, fl.y - th, tw, th)
        fl.cv.plot(x + 0.4, fl.y - 0.38, "o", color=col, ms=18, mec="white", mew=2)
        put(fl.cv, x + 0.64, fl.y - 0.38, head, 17, INK2, "bold", va="center")
        size = next(s for s in range(50, 30, -2) if text_width(big, s, "bold") <= tw - 0.5)
        put(fl.cv, x + 0.25, fl.y - 0.7, big, size, INK, "bold")
        put(fl.cv, x + 0.25, fl.y - 1.62, "\n".join(wrap(label, tw - 0.5, 18)), 18, INK, linespacing=1.2)
        put(fl.cv, x + 0.25, fl.y - th + 0.22, ci(lo, hi), 20, INK2, va="bottom")
    fl.y -= th + 0.45


def takeaway(fl: Flow):
    top = fl.y
    t = put(fl.cv, fl.x + 0.35, top - 0.3, "\n".join(wrap(
        "So far: the model reads the news rather than remembering the future, but no better than a 2013 word list.",
        fl.w - 0.7, 28, "bold")), 28, INK, "bold", linespacing=1.2)
    low = fl.bottom(t) - 0.3
    card(fl.cv, fl.x, low, fl.w, top - low)
    fl.y = low - 0.45


def cumulative(fl: Flow, n: Numbers):
    fl.section("RESULT", "Knowing the future adds nothing measurable")
    d = n.daily
    ax = fl.axes(5.3, left=1.4, below=0.8)
    for k in ("2024", "y", "y-1"):
        col, lab = VINTAGES[k]
        ax.plot(d.index, d[f"cum_{k}"] / 100, color=col, lw=4.2 if k == "y-1" else 3.2, label=lab,
                zorder=4 if k == "y-1" else 3)
    zero_line(ax)
    ax.set_xlim(pd.Timestamp(f"{d.index.min().year}-01-01"), d.index.max() + pd.Timedelta(days=60))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("Summed daily spread (%)")
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], loc="upper left", handlelength=1.8)
    fl.text(f"Daily spread of the best- over the worst-news decile, summed, not compounded, before costs: "
            f"{d['cum_y-1'].iloc[-1] / 100:.0f}% over ten years for vintage y−1. The later vintages did see the "
            f"period: they find its headlines more familiar ({num(n.exposure['y'], 3, True)} and "
            f"{num(n.exposure['2024'], 3, True)} nats per token). It does not show in returns.", 19, INK2,
            gap=0.45)


def tests(fl: Flow, n: Numbers):
    fl.section("THE SIX TESTS", "Fixed in advance; only test 1 holds")
    labels = {"t1": "1  Spread, vintage y−1", "t2": "2  Vintage y − y−1", "t3": "3  Vintage 2024 − y−1",
              "t4": "4  Top-5 context − placebo", "t5": "5  Top-5 context − none", "t6": "6  Placebo − none"}
    colors = {"t1": BLUE, "t2": ORANGE, "t3": AQUA}
    rows = [{"label": labels[k], "mean": n.tests[k][0], "lo": n.tests[k][1], "hi": n.tests[k][2],
             "color": colors.get(k, INK), "strong": True} for k in labels]
    ax = fl.axes(3.5, left=4.3, right=2.9, below=0.95)
    forest(ax, rows, "Spread, or difference of spreads (bp a day)", size=21, scale=2.2)


def sources(fl: Flow, n: Numbers):
    fl.section("WHERE THE SIGNAL COMES FROM", "Bad news; a 2013 word list finds it too")
    lm = n.lm.loc[["neg", "none", "pos"]]
    lo = min(n.deciles["lo"].min(), lm["lo"].min())
    hi = max(n.deciles["hi"].max(), lm["hi"].max())
    pad = 0.08 * (hi - lo)
    top = fl.y
    a1 = fl.axes(4.5, left=1.35, right=3.0, below=1.2)
    fl.y = top
    a2 = fl.axes(4.5, left=8.55, right=0.0, below=1.2)
    interval_points(a1, n.deciles.index, n.deciles, BLUE, connect=True, ms=15, lw=5.5)
    interval_points(a2, np.arange(3), lm, GRAY, ms=15, lw=5.5)
    a1.set_xticks(range(1, 11))
    a1.set_xlabel("LLM news decile (vintage y−1)")
    a1.set_ylabel("Next-day excess return (bp)")
    a2.set_xticks(range(3), ["Neg.", "None", "Pos."])
    a2.set_xlim(-0.6, 2.6)
    a2.set_xlabel("2013 word list")
    for ax in (a1, a2):
        ax.set_ylim(lo - pad, hi + pad)
        zero_line(ax)
    a2.tick_params(labelleft=False)
    for ax, x, v in ((a1, 1, n.deciles.loc[1, "mean"]), (a2, 0, lm.loc["neg", "mean"])):
        ax.annotate(num(v), (x, v), xytext=(20, 0), textcoords="offset points", va="center", fontsize=21,
                    color=INK, fontweight="bold")
    d = n.lm.loc["diff"]
    fl.bullets(["Word list: Loughran–McDonald lists as they stood at the end of 2013, so they cannot look ahead.",
                f"LLM − word list, same number of firms each day: {num(d['mean'], sign=True)} bp "
                f"{ci(d['lo'], d['hi'])}.",
                "Context arm: the prompt adds the 5 most relevant earlier headlines (BM25, past 92 days) instead of "
                f"5 random ones: {num(n.tests['t4'][0])} bp {ci(*n.tests['t4'][1:])}."], 19, gap=0.08)
    fl.space(0.35)


def caveats(fl: Flow, n: Numbers):
    fl.section("CAVEATS", "Two years carry most of the result")
    ax = fl.axes(3.6, left=1.35, below=0.7)
    yrs = n.by_year.index.to_numpy()
    late = yrs >= 2022
    interval_points(ax, yrs[~late], n.by_year[~late], BLUE, alpha=0.55, ms=13, lw=5)
    interval_points(ax, yrs[late], n.by_year[late], BLUE, ms=16, lw=5)
    ax.set_xticks(yrs, [f"’{y % 100:02d}" for y in yrs])
    ax.set_ylabel("Spread (bp a day)")
    zero_line(ax)
    ax.text(0.02, 0.96, f"2022–23: {n.late_days:.0%} of the days, {n.late_sum:.0%} of the summed spread",
            transform=ax.transAxes, va="top", fontsize=19, color=INK, fontweight="bold")
    fl.bullets(["One 1.3B model and one prompt; a larger model may read the news differently.",
                "Before trading costs; headlines are date-only, so returns run from the next open to its close.",
                "Only the US stocks that FNSPID's news covers."], 19, gap=0.08)
    fl.space(0.35)


def status(fl: Flow):
    fl.section("STATUS AND NEXT 8 DAYS", "Analysis done; write-up next")
    fl.bullets(["Done: cleaning and return join, 6.8M scored prompts, word-list baseline, six tests, figures, "
                "slides and this poster.",
                "Days 1–2: Sharpe ratio and the return regression promised in the proposal. Days 3–5: final "
                "report. Day 6: final poster. Day 7: code and README. Day 8: buffer.",
                "Changed from the proposal: dated vintages replace Llama 2 before vs after its cutoff, which "
                "would mix look-ahead with market change.",
                "Dropped: H3, entity masking; there is no look-ahead gap for it to close."], 19, gap=0.08)


# ---------------------------------------------------------------------------------------------------------- build

def draw(n: Numbers, ex: Example, headshot: Path | None):
    """The poster as a matplotlib figure, and each column's lowest y (inches), for the overflow check."""
    fig = plt.figure(figsize=(PW, PH), dpi=100)
    cv = canvas(fig)
    top = banner(fig, cv, headshot)
    left, centre, right = (Flow(fig, cv, c, top) for c in ("left", "centre", "right"))
    question(left)
    design(left, ex)
    built(left, n)
    takeaway(centre)
    glance(centre, n)
    cumulative(centre, n)
    tests(centre, n)
    sources(right, n)
    caveats(right, n)
    status(right)
    refs = put(cv, MARGIN, 0.85, "\n".join(wrap("References: " + REFS, PW - 2 * MARGIN, 17)), 17, INK2,
               linespacing=1.25)
    floor = refs.get_window_extent(left.r).y1 / fig.dpi + 0.25
    return fig, {"left": left.y, "centre": centre.y, "right": right.y, "floor": floor}


def build(n: Numbers, ex: Example, headshot: Path | None, out: Path) -> list[Path]:
    """Write poster.pdf and poster.png. Raises if a claim no longer holds, a column runs into the references,
    or the PNG is over the course's size limit."""
    check_claims(n)
    style()
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(RC):
        fig, ys = draw(n, ex, headshot)
        over = [c for c in ("left", "centre", "right") if ys[c] < ys["floor"]]
        if over:
            plt.close(fig)
            raise ValueError(f"columns run into the references: {over} ({ys})")
        pdf, png = out / "poster.pdf", out / "poster.png"
        fig.savefig(pdf)
        fig.savefig(png, dpi=PPI)
        plt.close(fig)
    Image.open(png).convert("RGB").save(png, dpi=(PPI, PPI), optimize=True)
    mb = png.stat().st_size / 1e6
    if mb >= MAX_MB:
        raise ValueError(f"poster.png is {mb:.1f} MB; the limit is {MAX_MB:.0f} MB")
    return [pdf, png]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=Path("data/results"))
    p.add_argument("--exposure", type=Path, default=Path("data/exposure/dind.csv"))
    p.add_argument("--headshot", type=Path, default=Path("deliverables/headshot.webp"))
    p.add_argument("--out", type=Path, default=Path("deliverables/m2"))
    a = p.parse_args()
    paths = build(load_numbers(a.results, a.exposure), example_scores(), a.headshot, a.out)
    print("\n".join(f"{q}  {q.stat().st_size / 1e6:.1f} MB" for q in paths))


if __name__ == "__main__":
    main()
