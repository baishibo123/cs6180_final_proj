"""The M2 progress deck: nine 16:9 slides drawn with matplotlib, and the narration script, from the results.

Numbers on the slides and in the script come from data/results/*.csv, data/exposure/dind.csv and the signal tables.
The few counts that only docs/results.md records are constants below. `check_claims` stops the build when a sentence
of the script no longer matches the numbers it speaks about.

Each slide is 13.333 x 7.5 in. The bottom-right corner (CAM) stays empty on every slide, for a webcam overlay.
Outputs: slides.pdf (vector, to present), png/slide_NN.png (1920 x 1080) and script.md (the narration, timed).

Usage (from the project root):
  .venv/bin/python -m pipeline.slides --headshot deliverables/headshot.webp --out deliverables/m2
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.figures import AQUA, AXIS, BLUE, GRAY, GRID, INK, INK2, ORANGE, style, zero_line  # noqa: E402

W, H = 40 / 3, 7.5                 # slide, inches (16:9; 1920 x 1080 at 144 dpi)
X0, X1 = 0.6, W - 0.6              # margins
CAM = (W - 3.1, 2.1)               # webcam corner: x from CAM[0] to W, y from 0 to CAM[1]; nothing is drawn there
FAMILY = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
PAPER, BAR = "#f3f3f3", "#4d4d4d"  # card fill; plan bars (neutral: tasks are not data series)
WPM = 130                          # speaking rate that times the script
TEAM = "6"                         # course team number, shown on the title slide
VINTAGES = {"y-1": (BLUE, "Vintage y−1 (free of look-ahead)"), "y": (ORANGE, "Vintage y (knows the news year)"),
            "2024": (AQUA, "Vintage 2024 (knows every year)")}

# Counts that docs/results.md §2 records and the result tables do not
N_HEADLINES, N_PROMPTS, N_FIRM_DAYS, GOLDEN = 1_224_863, "6.8M", 734_998, 0.006

# The slide-3 example. Chosen as typical: the range of its three scores (0.17) sits at the median range over all
# headlines (0.18), and it carries no price move and is not a list headline.
EXAMPLE = ("BA", "Boeing", "2019-03-11", "China orders its airlines to suspend use of Boeing 737 MAX 8 aircraft")


# ---------------------------------------------------------------------------------------------------------- numbers

@dataclass
class Numbers:
    tests: dict[str, tuple[float, float, float]]  # t1..t6 -> (mean, lo, hi), bp
    spread: dict[str, float]                      # contrast -> mean daily spread, bp
    deciles: pd.DataFrame                         # vintage y-1, index 1..10: mean, lo, hi (bp)
    daily: pd.DataFrame                           # per session: y-1, y, 2024 and cum_<vintage>, bp
    by_year: pd.DataFrame                         # vintage y-1 spread, index year: mean, lo, hi (bp)
    lm: pd.DataFrame                              # index neg, none, pos, spread, matched, diff: mean, lo, hi (bp)
    exposure: dict[str, float]                    # 'y', '2024' -> title log-likelihood gain, nats per token
    sessions: int
    late_days: float                              # share of sessions in 2022-2023
    late_sum: float                               # share of vintage y-1's summed spread earned in 2022-2023


def load_numbers(results: Path, dind: Path) -> Numbers:
    t = pd.read_csv(results / "tests.csv")
    t = t[t["set"] == "all"].set_index("stat")
    a = pd.read_csv(results / "panel_a.csv")
    a = a[a["set"] == "all"]
    dec = a[(a["contrast"] == "y-1") & a["stat"].str.fullmatch(r"D\d+")].copy()
    dec.index = dec["stat"].str[1:].astype(int)
    daily = pd.read_csv(results / "panel_b.csv", index_col="session", parse_dates=["session"])
    c = pd.read_csv(results / "panel_c.csv")
    yr = c[(c["set"] == "all") & (c["contrast"] == "y-1") & (c["stat"] == "spread")].set_index("year")
    e = pd.read_csv(dind, dtype={"year": str, "contrast": str})
    e = e[(e["year"] == "mean") & (e["part"] == "title")].set_index("contrast")["delta"]
    late = daily.index.year >= 2022
    return Numbers(
        tests={k: (r["mean"], r["lo"], r["hi"]) for k, r in t.iterrows()},
        spread=a[a["stat"] == "spread"].set_index("contrast")["mean"].to_dict(),
        deciles=dec[["mean", "lo", "hi"]].sort_index(), daily=daily, by_year=yr[["mean", "lo", "hi"]],
        lm=pd.read_csv(results / "lm.csv").set_index("stat")[["mean", "lo", "hi"]],
        exposure={k: float(e[k]) for k in ("y", "2024")}, sessions=int(t.loc["t1", "sessions"]),
        late_days=float(late.mean()), late_sum=float(daily.loc[late, "y-1"].sum() / daily["y-1"].sum()))


def check_claims(n: Numbers) -> None:
    """Raise if a sentence of the script no longer matches the numbers it speaks about."""
    def excludes_zero(lo: float, hi: float) -> bool:
        return lo > 0 or hi < 0

    bad = []
    if not (n.tests["t1"][1] > 0):
        bad.append("test 1 no longer holds")
    bad += [f"{k} now excludes zero" for k in ("t2", "t3", "t4", "t5", "t6") if excludes_zero(*n.tests[k][1:])]
    if excludes_zero(n.lm.loc["diff", "lo"], n.lm.loc["diff", "hi"]):
        bad.append("the LLM - word list difference now excludes zero")
    if not 0.2 <= upper_share(n) <= 0.3:
        bad.append(f"'about a quarter' no longer fits ({upper_share(n):.0%})")
    if n.late_sum < 0.6:
        bad.append("2022-2023 no longer carry most of the summed spread")
    if n.deciles["mean"].idxmin() != 1:
        bad.append("decile 1 is no longer the lowest")
    if n.lm.loc[["neg", "none", "pos"], "mean"].idxmin() != "neg":
        bad.append("negative tone is no longer the lowest group")
    if min(n.exposure.values()) <= 0:
        bad.append("later vintages no longer find the titles more familiar")
    if bad:
        raise ValueError("; ".join(bad))


def upper_share(n: Numbers) -> float:
    """The larger upper bound of the two look-ahead gaps, as a share of vintage y-1's spread."""
    return max(n.tests["t2"][2], n.tests["t3"][2]) / n.tests["t1"][0]


@dataclass(frozen=True)
class Example:
    ticker: str
    company: str
    date: str
    headline: str
    scores: dict  # route (y-1, y, 2024) -> s


def example_scores(key=EXAMPLE, paths=None) -> Example:
    """The three scores s of one headline, read from the main signal table."""
    from pipeline.analysis import Paths, label_score
    from pipeline.scoring import row_ids

    ticker, company, date, text = key
    p = paths or Paths()
    h = pd.read_parquet(p.headlines, columns=["date", "ticker", "url", "headline"], filters=[("ticker", "==", ticker)])
    h = h[(h["date"] == pd.Timestamp(date)) & (h["headline"] == text)]
    if h.empty:
        raise ValueError(f"example headline not found: {key}")
    m = pd.read_parquet(p.main, columns=["row_id", "date", "vintage", "lp_good", "lp_bad", "label_mass"],
                        filters=[("row_id", "in", row_ids(h).tolist())])
    y, v = m["date"].dt.year, m["vintage"]
    m["route"] = np.select([v == y - 1, v == y, v == 2024], ["y-1", "y", "2024"], "")
    s = m.assign(s=label_score(m)).groupby("route")["s"].mean()
    return Example(ticker, company, date, text, {k: float(s[k]) for k in ("y-1", "y", "2024")})


# ---------------------------------------------------------------------------------------------------------- drawing

def num(x: float, d: int = 1, sign: bool = False) -> str:
    return (f"{x:+.{d}f}" if sign else f"{x:.{d}f}").replace("-", "−")


def ci(lo: float, hi: float) -> str:
    return f"[{num(lo)}, {num(hi)}]"


def spoken(x: float) -> str:
    return f"minus {abs(x):.1f}" if x < 0 else f"{x:.1f}"


def text_width(s: str, size: float, weight: str = "normal") -> float:
    """Width of s set in the slide font, inches."""
    if not s:
        return 0.0
    return TextPath((0, 0), s, prop=FontProperties(family=FAMILY, size=size, weight=weight)).get_extents().width / 72


def wrap(s: str, width: float, size: float, weight: str = "normal") -> list[str]:
    """Greedy line breaks at plain spaces, so that no line is wider than `width` inches. A no-break space
    (U+00A0) keeps its neighbours on one line."""
    lines = []
    for block in s.split("\n"):
        cur = ""
        for word in (w for w in block.split(" ") if w):
            trial = f"{cur} {word}" if cur else word
            if cur and text_width(trial, size, weight) > width:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        lines.append(cur)
    return lines


def canvas(fig):
    """A full-page axes whose data units are inches, for text and shapes."""
    fw, fh = fig.get_size_inches()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, fw)
    ax.set_ylim(0, fh)
    ax.axis("off")
    return ax


def put(cv, x, y, s, size, color=INK, weight="normal", ha="left", va="top", **kw):
    return cv.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, **kw)


def para(cv, x, y, s, width, size, color=INK, weight="normal", spacing=1.3) -> float:
    """Wrapped text with its top at y; returns the y of its last line's bottom, inches."""
    lines = wrap(s, width, size, weight)
    put(cv, x, y, "\n".join(lines), size, color, weight, linespacing=spacing)
    return y - ((len(lines) - 1) * spacing + 1.0) * size * 1.2 / 72


def bullets(cv, x, y, items, width, size, color=INK, gap=0.16) -> float:
    for item in items:
        put(cv, x, y, "•", size, INK2)
        y = para(cv, x + 0.3, y, item, width - 0.3, size, color) - gap
    return y


def card(cv, x, y, w, h, fill=PAPER):
    cv.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fill, ec="none",
                                zorder=0))


def axes_in(fig, x, y, w, h):
    """An axes placed in inches from the page's bottom-left corner."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes([x / fw, y / fh, w / fw, h / fh])


def frame(fig, kicker: str, headline: str):
    """Kicker and headline; returns the canvas and the y where the content may start."""
    cv = canvas(fig)
    put(cv, X0, H - 0.4, kicker, 12, INK2, "bold")
    return cv, para(cv, X0, H - 0.7, headline, X1 - X0, 25, INK, "bold", spacing=1.1) - 0.3


def footer(cv, i: int, n: int) -> None:
    put(cv, X0, 0.3, f"Shibo Bai  ·  CS6180 M2  ·  {i} / {n}", 10, INK2, va="bottom")


def circle_crop(path: Path, px: int = 900) -> np.ndarray:
    """RGBA square of the photo's centre, transparent outside the inscribed circle."""
    from PIL import Image, ImageDraw

    im = Image.open(path).convert("RGB")
    w, h = im.size
    side = int(min(w, h) * 0.94)
    cx, cy = w / 2, h * 0.5
    box = (int(cx - side / 2), int(max(0, cy - side / 2)), int(cx + side / 2), int(max(0, cy - side / 2) + side))
    im = im.crop(box).resize((px, px), Image.LANCZOS)
    mask = Image.new("L", (px * 4, px * 4), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, px * 4 - 1, px * 4 - 1), fill=255)
    im.putalpha(mask.resize((px, px), Image.LANCZOS))
    return np.asarray(im)


def chart_axes(fig, x, y, w, h):
    ax = axes_in(fig, x, y, w, h)
    ax.tick_params(labelsize=14)
    return ax


def interval_points(ax, xs, d: pd.DataFrame, color, alpha=1.0, connect=False, ms=9, lw=3.0):
    """Means with their 95% intervals; `lw` is the interval width, the connecting line takes 0.6 of it."""
    ax.vlines(xs, d["lo"], d["hi"], color=color, lw=lw, alpha=0.4 * alpha, zorder=2)
    if connect:
        ax.plot(xs, d["mean"], color=color, lw=0.6 * lw, alpha=0.8 * alpha, zorder=3)
    ax.plot(xs, d["mean"], "o", color=color, ms=ms, mec="white", mew=ms / 6, alpha=alpha, zorder=4)


# ---------------------------------------------------------------------------------------------------------- slides

@dataclass
class Ctx:
    n: Numbers
    ex: Example
    headshot: Path | None


def s_title(fig, c: Ctx):
    cv = canvas(fig)
    put(cv, X0, 6.45, "CS6180 FINAL PROJECT  ·  M2 PROGRESS PRESENTATION", 13, INK2, "bold")
    lines = ["Did the LLM read the news,", "or remember the future?"]
    size = next(s for s in range(42, 20, -1) if max(text_width(t, s, "bold") for t in lines) <= 7.7)
    put(cv, X0, 5.9, "\n".join(lines), size, INK, "bold", linespacing=1.1)
    para(cv, X0, 3.95, "Measuring look-ahead bias in LLM-based stock return prediction from news headlines", 7.4, 20,
         INK2)
    put(cv, X0, 2.6, "Shibo Bai", 26, INK, "bold")
    put(cv, X0, 2.05, f"Team #{TEAM}", 18, INK2)
    d, cx, cy = 3.3, 10.45, 4.3
    ax = axes_in(fig, cx - d / 2, cy - d / 2, d, d)
    ax.axis("off")
    if c.headshot and Path(c.headshot).exists():
        ax.imshow(circle_crop(Path(c.headshot)))
    else:
        ax.add_patch(Circle((0.5, 0.5), 0.5, transform=ax.transAxes, fc=GRID, ec="none"))
        ax.text(0.5, 0.5, "headshot", transform=ax.transAxes, ha="center", va="center", color=INK2, fontsize=14)
    ax.add_patch(Circle((0.5, 0.5), 0.5, transform=ax.transAxes, fc="none", ec=GRID, lw=3))


def year_x(yr, x, w, lo, hi):
    return x + (yr - lo) / (hi - lo) * w


def s_why(fig, c: Ctx):
    cv, top = frame(fig, "PROJECT  ·  WHY IT MATTERS", "A back-test on old news may measure memory, not prediction")
    bullets(cv, X0, top - 0.1, [
        "LLM scores on news headlines predict next-day stock returns (Lopez-Lira & Tang, 2023).",
        "On old news, the model may already have read what happened next (Lopez-Lira, Tang & Zhu, 2025); others "
        "find the bias modest (He et al., 2025).",
        "Who needs the answer: anyone back-testing an LLM on historical text, and my own market models, before "
        "they take in news."], width=5.5, size=17)
    # timeline: a model trained on text up to 2024 reads a headline from March 2019
    x, w, lo, hi = 6.9, 5.8, 2013.0, 2025.2
    ax_y, bar_y, head = 2.75, 4.15, 2019.19
    xs = lambda yr: year_x(yr, x, w, lo, hi)  # noqa: E731
    cv.add_patch(FancyArrowPatch((x, ax_y), (x + w + 0.15, ax_y), arrowstyle="-|>", mutation_scale=16, lw=1.2,
                                 color=AXIS))
    for yr in range(2014, 2025, 2):
        cv.plot([xs(yr)] * 2, [ax_y - 0.06, ax_y + 0.06], color=AXIS, lw=1.2)
        put(cv, xs(yr), ax_y - 0.14, str(yr), 13, INK2, ha="center")
    put(cv, x + 0.05, bar_y + 0.75, "Text a model released in 2024 was trained on", 15, INK, "bold")
    cv.add_patch(Rectangle((xs(lo), bar_y), xs(head) - xs(lo), 0.42, fc=AQUA, alpha=0.35, ec="none"))
    cv.add_patch(Rectangle((xs(head), bar_y), xs(2025) - xs(head), 0.42, fc=AQUA, ec="none"))
    put(cv, (xs(head) + xs(2025)) / 2, bar_y - 0.08, "after the headline", 13, INK, "bold", ha="center")
    cv.plot([xs(head)] * 2, [ax_y, bar_y + 0.42], color=INK, lw=1.4, ls=(0, (4, 3)))
    cv.plot(xs(head), ax_y, "o", color=INK, ms=10, mec="white", mew=1.5)
    put(cv, xs(head) - 0.12, ax_y + 0.85, "Headline,\nMarch 2019", 15, INK, "bold", ha="right", linespacing=1.15)
    put(cv, xs(head) + 0.12, ax_y + 0.85, "Return the\nnext day", 15, INK2, ha="left", linespacing=1.15)
    para(cv, x, ax_y - 0.5, "The model may simply remember how the story ended.", CAM[0] - x - 0.15, 15, INK)


def s_design(fig, c: Ctx):
    cv, top = frame(fig, "PROJECT  ·  APPROACH", "Same headline, same day; only the training cutoff changes")
    y = para(cv, X0, top, "DatedGPT: 12 yearly vintages (2013–2024) of one 1.3B model, each trained only on text "
             "up to its year.", X1 - X0, 16, INK2) - 0.25
    ex = c.ex
    day = pd.Timestamp(ex.date)
    put(cv, X0, y, f"EXAMPLE  ·  {ex.company} ({ex.ticker}), {day:%B} {day.day}, {day.year}", 12, INK2, "bold")
    y = para(cv, X0, y - 0.3, f"“{ex.headline}”", X1 - X0, 21, INK) - 0.4
    # routing rows: label | training-text bar on a year axis | score
    lx, bx, bw, sx = X0, 4.2, 5.6, 11.6
    lo, hi = 2012.6, 2025.4
    xs = lambda yr: year_x(yr, bx, bw, lo, hi)  # noqa: E731
    yr = day.year
    rows = [("y-1", f"Vintage {yr - 1}  (y−1)", f"cannot know {yr}", yr - 1),
            ("y", f"Vintage {yr}  (y)", "has read the news year", yr),
            ("2024", "Vintage 2024", "has read every year", 2024)]
    put(cv, sx, y, "Score s = P(good) − P(bad)", 13, INK2, "bold", ha="right")
    y -= 0.55
    first = y
    for key, name, desc, end in rows:
        col = VINTAGES[key][0]
        put(cv, lx, y + 0.13, name, 16, INK, "bold", va="center")
        put(cv, lx, y - 0.15, desc, 13, INK2, va="center")
        cv.add_patch(Rectangle((xs(lo), y - 0.13), xs(end + 1) - xs(lo), 0.26, fc=col, ec="none"))
        put(cv, sx, y, num(ex.scores[key], 2), 19, INK, "bold", ha="right", va="center")
        y -= 0.58
    axis_y = y + 0.2
    hx = xs(yr + (day.day_of_year - 1) / 365)
    cv.plot([hx] * 2, [axis_y, first + 0.32], color=INK, lw=1.3, ls=(0, (4, 3)))
    put(cv, hx, first + 0.36, "headline", 12, INK, "bold", ha="center", va="bottom")
    cv.plot([xs(lo), xs(hi)], [axis_y] * 2, color=AXIS, lw=1.2)
    for t in range(2014, 2025, 2):
        cv.plot([xs(t)] * 2, [axis_y - 0.05, axis_y + 0.05], color=AXIS, lw=1.2)
        put(cv, xs(t), axis_y - 0.1, str(t), 12, INK2, ha="center")
    y = axis_y - 0.55
    y = para(cv, X0, y, "Look-ahead premium = spread(y or 2024) − spread(y−1), same firms, same days",
             CAM[0] - X0 - 0.3, 16, INK, "bold") - 0.12
    para(cv, X0, y, "Changed from the proposal: Llama 2 before vs after its cutoff would mix look-ahead with market "
         "change.", CAM[0] - X0 - 0.3, 12.5, INK2)


def s_built(fig, c: Ctx):
    n = c.n
    cv, top = frame(fig, "PROGRESS  ·  WHAT IS BUILT",
                    f"Built and run: {N_HEADLINES / 1e6:.1f}M headlines × 3 vintages, 6 pre-set tests")
    steps = [("NEWS", f"{N_HEADLINES:,}", "FNSPID headlines, 2014–2023, after cleaning"),
             ("LLM SCORING", N_PROMPTS, "prompts: each headline × 3 vintages, asking good / bad / neutral, "
              "on one cloud GPU"),
             ("SCORE", f"{N_FIRM_DAYS:,}", "firm-days, each with the mean score\n"
              + "s = P(good) − P(bad)".replace(" ", "\u00a0")),
             ("PORTFOLIOS", f"{n.sessions:,} days", "firms ranked into ten deciles within each trading day"),
             ("TESTS", "6 tests", "next-day return minus SPY; block-bootstrap 95% intervals; fixed in advance")]
    gap = 0.32
    bw = (X1 - X0 - gap * (len(steps) - 1)) / len(steps)
    bh = 2.75
    by = top - 0.2 - bh
    for i, (label, big, desc) in enumerate(steps):
        x = X0 + i * (bw + gap)
        card(cv, x, by, bw, bh)
        put(cv, x + 0.18, by + bh - 0.2, label, 12, INK2, "bold")
        put(cv, x + 0.18, by + bh - 0.52, big, 22, INK, "bold")
        para(cv, x + 0.18, by + bh - 1.12, desc, bw - 0.34, 13.5, INK)
        if i:
            cv.add_patch(FancyArrowPatch((x - gap + 0.04, by + bh / 2), (x - 0.04, by + bh / 2), arrowstyle="-|>",
                                         mutation_scale=16, lw=1.4, color=AXIS))
    y = by - 0.45
    col = (CAM[0] - X0 - 0.6) / 3
    for i, (label, desc) in enumerate([
            ("BASELINE", "Loughran–McDonald word lists as they stood at the end of 2013, so they cannot look ahead."),
            ("CONTEXT ARM", "The prompt also shows the 5 most related earlier headlines, or 5 placebo headlines."),
            ("CHECKS", f"fp16 scores checked against a full-precision reference (largest gap {GOLDEN}); a rerun "
             "reproduces every table.")]):
        x = X0 + i * (col + 0.3)
        put(cv, x, y, label, 12, INK2, "bold")
        para(cv, x, y - 0.3, desc, col, 15, INK)


def cumulative(fig, c: Ctx, keys: list[str]):
    d = c.n.daily
    ax = chart_axes(fig, 1.35, 1.2, 7.95, 4.45)
    allv = d[[f"cum_{k}" for k in VINTAGES]] / 100
    pad = 0.08 * (allv.max().max() - allv.min().min())
    for k in keys[::-1]:
        col, lab = VINTAGES[k]
        ax.plot(d.index, d[f"cum_{k}"] / 100, color=col, lw=2.4 if k == "y-1" else 1.9, label=lab,
                zorder=4 if k == "y-1" else 3)
    ax.set_ylim(allv.min().min() - pad, allv.max().max() + pad)
    ax.set_xlim(pd.Timestamp(f"{d.index.min().year}-01-01"), d.index.max() + pd.Timedelta(days=60))
    zero_line(ax)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("Summed daily spread (%)", fontsize=15)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(VINTAGES[k][1]) for k in keys]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", fontsize=14,
              handlelength=1.6)
    return ax


def s_signal(fig, c: Ctx):
    n = c.n
    cv, top = frame(fig, "PROGRESS  ·  RESULT 1", "A model that never saw the future still predicts returns")
    para(cv, X0, top, "Each headline is scored by the vintage trained only on text from before its year (vintage "
         "y−1).", X1 - X0, 16, INK2)
    cumulative(fig, c, ["y-1"])
    m, lo, hi = n.tests["t1"]
    x = 9.75
    put(cv, x, 5.55, f"{num(m)} bp", 46, INK, "bold")
    y = para(cv, x, 4.7, "a day, top news decile minus bottom decile", X1 - x, 16, INK2) - 0.12
    y = para(cv, x, y, f"95% interval {ci(lo, hi)}", X1 - x, 17, INK) - 0.12
    y = para(cv, x, y, f"{n.sessions:,} trading days, 2014–2023", X1 - x, 14, INK2) - 0.12
    para(cv, x, y, f"Summed over ten years: {n.daily['cum_y-1'].iloc[-1] / 100:.0f}%, not compounded, before "
         "trading costs", X1 - x, 14, INK2)


def s_lookahead(fig, c: Ctx):
    n = c.n
    cv, top = frame(fig, "PROGRESS  ·  RESULT 2", "Knowing the future adds nothing measurable")
    para(cv, X0, top, f"Vintages y and 2024 did see the period: its headlines are more familiar to them "
         f"({num(n.exposure['y'], 2, True)} and {num(n.exposure['2024'], 2, True)} nats per token).", X1 - X0, 16,
         INK2)
    cumulative(fig, c, ["y-1", "y", "2024"])
    x = 9.75
    put(cv, x, 5.55, "GAP TO VINTAGE y−1, bp a day", 12, INK2, "bold")
    y = 5.15
    for k, t in (("y", "t2"), ("2024", "t3")):
        col = VINTAGES[k][0]
        cv.plot(x + 0.1, y - 0.15, "o", color=col, ms=11, mec="white", mew=1.5)
        put(cv, x + 0.3, y, f"Vintage {k}", 17, INK, "bold")
        m, lo, hi = n.tests[t]
        put(cv, x + 0.3, y - 0.36, f"{num(m)}  {ci(lo, hi)}", 17, INK)
        y -= 0.95
    hi = max(n.tests["t2"][2], n.tests["t3"][2])
    para(cv, x, y + 0.05, f"95% upper bound: {num(hi)} bp, about a quarter of the {num(n.tests['t1'][0])} bp "
         "signal", X1 - x, 15, INK)


def s_sources(fig, c: Ctx):
    n = c.n
    cv, top = frame(fig, "PROGRESS  ·  RESULT 3",
                    "The signal is bad news, and a 2013 word list finds it too")
    lm = n.lm.loc[["neg", "none", "pos"]]
    lo = min(n.deciles["lo"].min(), lm["lo"].min())
    hi = max(n.deciles["hi"].max(), lm["hi"].max())
    pad = 0.08 * (hi - lo)
    y0, h = 1.75, top - 1.75 - 0.25
    a1 = chart_axes(fig, 1.4, y0, 4.6, h)
    interval_points(a1, n.deciles.index, n.deciles, BLUE, connect=True)
    a1.set_xticks(range(1, 11))
    a1.set_xlabel("LLM news decile (vintage y−1)", fontsize=15)
    a1.set_ylabel("Next-day excess return (bp)", fontsize=15)
    a2 = chart_axes(fig, 6.5, y0, 2.6, h)
    interval_points(a2, np.arange(3), lm, GRAY)
    a2.set_xticks(range(3), ["Negative", "None", "Positive"])
    a2.set_xlim(-0.6, 2.6)
    a2.set_xlabel("2013 word-list tone", fontsize=15)
    for ax in (a1, a2):
        ax.set_ylim(lo - pad, hi + pad)
        zero_line(ax)
    a2.tick_params(labelleft=False)
    a1.annotate(num(n.deciles.loc[1, "mean"]), (1, n.deciles.loc[1, "mean"]), xytext=(12, 0),
                textcoords="offset points", va="center", fontsize=15, color=INK, fontweight="bold")
    a2.annotate(num(lm.loc["neg", "mean"]), (0, lm.loc["neg", "mean"]), xytext=(12, 0), textcoords="offset points",
                va="center", fontsize=15, color=INK, fontweight="bold")
    x = 9.5
    y = top - 0.05
    for label, sub, (m, l, u) in (
            ("LLM − WORD LIST", "same number of firms on each side, every day",
             tuple(n.lm.loc["diff", ["mean", "lo", "hi"]])),
            ("CONTEXT IN THE PROMPT", "5 related earlier headlines vs 5 placebo headlines", n.tests["t4"])):
        put(cv, x, y, label, 12, INK2, "bold")
        y = para(cv, x, y - 0.3, sub, X1 - x, 14, INK2) - 0.1
        put(cv, x, y, f"{num(m, sign=True)} bp", 22, INK, "bold")
        put(cv, x, y - 0.42, ci(l, u), 16, INK)
        y -= 1.05


def s_caveats(fig, c: Ctx):
    n = c.n
    cv, top = frame(fig, "CHALLENGES  ·  CAVEATS", "Caveat: two years carry most of the result")
    ax = chart_axes(fig, 1.4, 1.3, 7.2, top - 1.3 - 0.2)
    yrs = n.by_year.index.to_numpy()
    late = yrs >= 2022
    interval_points(ax, yrs[~late], n.by_year[~late], BLUE, alpha=0.55)
    interval_points(ax, yrs[late], n.by_year[late], BLUE, ms=11)
    ax.set_xticks(yrs, [str(y) for y in yrs])
    ax.set_ylabel("Daily spread, vintage y−1 (bp)", fontsize=15)
    zero_line(ax)
    ax.text(0.02, 0.97, f"2022–2023: {n.late_days:.0%} of the days,\n{n.late_sum:.0%} of the summed spread",
            transform=ax.transAxes, va="top", fontsize=16, color=INK, fontweight="bold", linespacing=1.25)
    x = 9.2
    put(cv, x, top - 0.05, "ALSO KEEP IN MIND", 12, INK2, "bold")
    bullets(cv, x, top - 0.45, [
        "One 1.3B model and one prompt; a larger model may read the news differently.",
        "Before trading costs; the spread trades both ends every day.",
        "Only the US stocks that FNSPID's news covers."], width=X1 - x, size=15)


PLAN = [("Sharpe ratio and the return regression (date-clustered SE) promised in the proposal", 1, 2),
        ("Final report", 3, 5),
        ("Poster on the course template", 6, 6),
        ("Code: merge branches; README with the commands to reproduce", 7, 7),
        ("Buffer", 8, 8)]


def s_plan(fig, c: Ctx):
    cv, top = frame(fig, "PLAN  ·  FINAL WEEK", "Final 8 days: the promised metrics, then the write-up")
    gx, dw, rh = 4.75, 0.6, 0.7
    put(cv, X0, top - 0.05, "Owner of every task: Shibo", 14, INK2, "bold")
    y = top - 0.5
    for d in range(1, 9):
        put(cv, gx + (d - 0.5) * dw, y, f"Day {d}", 12, INK2, "bold", ha="center")
    y -= 0.42
    for i, (task, a, b) in enumerate(PLAN):
        yc = y - i * rh - rh / 2
        if i % 2 == 0:
            cv.add_patch(Rectangle((X0 - 0.1, yc - rh / 2), gx + 8 * dw - X0 + 0.2, rh, fc="#fafafa", ec="none",
                                   zorder=0))
        lines = wrap(task, gx - X0 - 0.25, 14)
        put(cv, X0, yc, "\n".join(lines), 14, INK, va="center", linespacing=1.2)
        cv.add_patch(FancyBboxPatch((gx + (a - 1) * dw + 0.05, yc - 0.17), (b - a + 1) * dw - 0.1, 0.34,
                                    boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=GRID if task == "Buffer" else BAR, ec="none"))
    for d in range(9):
        cv.plot([gx + d * dw] * 2, [y - len(PLAN) * rh, y + 0.05], color=GRID, lw=0.8, zorder=0)
    x = 10.05
    yy = top - 0.05
    for label, body in (("DROPPED", "H3, entity masking: there is no look-ahead gap for it to close"),
                        ("EXPECTED CHALLENGE", "Explaining why 2022–2023 carry most of the spread")):
        put(cv, x, yy, label, 12, INK2, "bold")
        yy = para(cv, x, yy - 0.3, body, X1 - x, 15, INK) - 0.3
    card(cv, X0, 0.62, CAM[0] - X0 - 0.3, 0.9)
    lines = wrap("So far: the model reads the news rather than remembering the future, but no better than a 2013 "
                 "word list.", CAM[0] - X0 - 0.7, 15, "bold")
    put(cv, X0 + 0.2, 0.62 + 0.45, "\n".join(lines), 15, INK, "bold", va="center", linespacing=1.25)


SLIDES = [("Title", s_title), ("Why it matters", s_why), ("Approach", s_design), ("What is built", s_built),
          ("Result 1: the signal", s_signal), ("Result 2: no look-ahead premium", s_lookahead),
          ("Result 3: bad news and the word list", s_sources), ("Caveats", s_caveats), ("Plan", s_plan)]


# ---------------------------------------------------------------------------------------------------------- script

def narration(n: Numbers, ex: Example) -> list[str]:
    """What to say on each slide, in SLIDES order. Every number is read from `n`."""
    t = n.tests
    lm = n.lm
    return [
        "Hi, I'm Shibo Bai. My question: when a language model predicts stock returns from the "
        "news, is it reading the news, or remembering the future?",

        "Lopez-Lira and Tang found that LLM scores on headlines predict next-day returns. But on old news, the model "
        "may already have read what happened next, so a back-test can measure memory, not prediction. Studies "
        "disagree on how big this bias is. That matters to anyone testing an LLM on historical data, including me.",

        "I use DatedGPT: twelve yearly versions of one 1.3-billion-parameter model, each trained only on text up to "
        f"its year. Every headline is scored three times. For this {ex.company} headline from "
        f"{pd.Timestamp(ex.date).year}, the {pd.Timestamp(ex.date).year - 1} version cannot know what came next, the "
        f"{pd.Timestamp(ex.date).year} version has read that year, and the 2024 version has read everything. Same "
        "headline, same firms, same day: any gap in returns is the look-ahead premium. My proposal's before-and-after "
        "design would have mixed in market changes.",

        f"All of this is built and has run end to end: {N_HEADLINES / 1e6:.1f} million headlines from 2014 to 2023, "
        f"{N_PROMPTS[:-1]} million prompts on one cloud GPU. The score is the probability of good minus bad. Each day, "
        "I rank firms into ten groups and measure the next day's return against the market. The six tests were "
        "fixed before I saw any returns.",

        "First result: the model that could not see the future still predicts. The best-news decile beats the "
        f"worst-news decile by {t['t1'][0]:.1f} basis points a day, before costs.",

        "Now add the two models that did see the future. The lines sit almost on top of each other. Their gaps are "
        f"{spoken(t['t2'][0])} and {spoken(t['t3'][0])} basis points, and both intervals include zero, so any premium "
        f"is at most about {max(t['t2'][2], t['t3'][2]):.0f} basis points. These models did see the period: they "
        "find its headlines more familiar. It just didn't help them predict.",

        "Where does the signal come from? Mostly bad news: the worst decile loses "
        f"{abs(n.deciles.loc[1, 'mean']):.1f} basis points the next day. A 2013 word list finds the same: firms with "
        f"negative words lose {abs(lm.loc['neg', 'mean']):.1f}. At the same number of firms, the LLM beats the list "
        f"by only {lm.loc['diff', 'mean']:.1f} basis point, within noise. And adding related past headlines to the "
        "prompt didn't help.",

        f"Two caveats. 2022 and 2023 carry {n.late_sum * 100:.0f} percent of the total, and the earlier years are much "
        "weaker. And this is one small model with one prompt, before trading costs.",

        "For the final eight days, it's all me: two days for the Sharpe ratio and regression promised in my proposal, "
        "three for the report, one each for the poster and code cleanup, and one as buffer. I dropped entity "
        "masking: there's no look-ahead gap for it to close. So far, the model reads the news, but no better than a "
        "2013 word list. Thanks!",
    ]


def script_md(n: Numbers, ex: Example) -> str:
    texts = narration(n, ex)
    words = [len(t.split()) for t in texts]
    rows = "\n".join(f"| {i} | {title} | {w} | {w / WPM * 60:.0f} |"
                     for i, ((title, _), w) in enumerate(zip(SLIDES, words), 1))
    total = sum(words)
    body = "\n\n".join(f"## {i}. {title} (~{w / WPM * 60:.0f} s)\n\n{t}"
                       for i, ((title, _), t, w) in enumerate(zip(SLIDES, texts, words), 1))
    return (f"# M2 narration script\n\nGenerated by `python -m pipeline.slides`; every number is read from the "
            f"results. Timed at {WPM} words a minute: {total} words, about {total / WPM:.1f} minutes. The limit is "
            f"4 minutes.\n\n| Slide | Title | Words | Seconds |\n|---|---|---|---|\n{rows}\n\n{body}\n")


# ---------------------------------------------------------------------------------------------------------- build

def cam_intrusions(fig) -> list[str]:
    """Texts and chart axes that reach into the webcam corner, as short descriptions (empty when the corner is
    clear). The full-slide canvas itself is exempt."""
    r = fig.canvas.get_renderer()
    dpi = fig.dpi

    def inside(bb) -> bool:
        return bb.x1 / dpi > CAM[0] and bb.y0 / dpi < CAM[1] and bb.width > 0 and bb.height > 0

    found = [f"text {t.get_text()[:40]!r}" for t in fig.findobj(matplotlib.text.Text)
             if t.get_visible() and t.get_text().strip() and inside(t.get_window_extent(r))]
    found += [f"axes at {ax.get_position().bounds}" for ax in fig.axes[1:] if inside(ax.get_window_extent(r))]
    return found


def build(n: Numbers, ex: Example, headshot: Path | None, out: Path) -> list[Path]:
    """Draw every slide into slides.pdf and png/slide_NN.png, and write script.md; returns the paths written.
    Raises if a spoken claim no longer holds or if anything is drawn in the webcam corner."""
    check_claims(n)
    style()
    out.mkdir(parents=True, exist_ok=True)
    (out / "png").mkdir(exist_ok=True)
    ctx = Ctx(n, ex, headshot)
    paths = [out / "slides.pdf"]
    with PdfPages(paths[0]) as pdf:
        for i, (title, draw) in enumerate(SLIDES, 1):
            fig = plt.figure(figsize=(W, H))
            draw(fig, ctx)
            if bad := cam_intrusions(fig):
                raise ValueError(f"slide {i} ({title}) draws in the webcam corner: {bad}")
            if i > 1:
                footer(fig.axes[0], i, len(SLIDES))
            pdf.savefig(fig)
            p = out / "png" / f"slide_{i:02d}.png"
            fig.savefig(p, dpi=144)
            paths.append(p)
            plt.close(fig)
    (out / "script.md").write_text(script_md(n, ex))
    return paths + [out / "script.md"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=Path("data/results"))
    p.add_argument("--exposure", type=Path, default=Path("data/exposure/dind.csv"))
    p.add_argument("--headshot", type=Path, default=Path("deliverables/headshot.webp"))
    p.add_argument("--out", type=Path, default=Path("deliverables/m2"))
    a = p.parse_args()
    paths = build(load_numbers(a.results, a.exposure), example_scores(), a.headshot, a.out)
    print(f"{len(paths) - 2} slides -> {a.out}")


if __name__ == "__main__":
    main()
