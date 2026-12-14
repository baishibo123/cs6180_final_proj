"""Figures for the final report, sized for the NeurIPS text block (5.5 in wide) with 8-9 pt type.

Same data and colours as pipeline.figures (vintage y-1 blue, y orange, 2024 aqua, dictionary gray), but no titles
drawn inside the figure: the LaTeX caption carries them.

Usage (from the project root):
  .venv/bin/python -m pipeline.paper_figures --results data/results --out report/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.figures import AQUA, AXIS, BLUE, GRAY, INK, INK2, MONTHS, ORANGE, style, zero_line  # noqa: E402
from pipeline.slides import Example, example_scores, interval_points, load_numbers, num  # noqa: E402

TW = 5.5  # NeurIPS text width, inches
VINT = {"y-1": (BLUE, "Vintage y−1 (free of look-ahead)"), "y": (ORANGE, "Vintage y (knows the news year)"),
        "2024": (AQUA, "Vintage 2024 (knows every year)")}
RC = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
      "axes.linewidth": 0.6, "grid.linewidth": 0.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
      "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.titlesize": 8.5, "axes.titleweight": "bold"}


def save(fig, out: Path, name: str) -> Path:
    p = out / f"{name}.pdf"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.02)  # preview only
    plt.close(fig)
    return p


def dodge(ax, cats, series: dict, connect: bool, width=0.22, ms=3.2, lw=1.4):
    x = np.arange(len(cats), dtype=float)
    k = len(series)
    for j, (label, (color, d)) in enumerate(series.items()):
        d = d.reindex(cats)
        xs = x + (j - (k - 1) / 2) * width
        ax.vlines(xs, d["lo"], d["hi"], color=color, lw=lw, alpha=0.45, zorder=2)
        if connect:
            ax.plot(xs, d["mean"], color=color, lw=0.9, alpha=0.9, zorder=3)
        ax.plot(xs, d["mean"], "o", color=color, ms=ms, mec="white", mew=0.5, zorder=4, label=label)
    ax.set_xticks(x)
    zero_line(ax)


def fig_design(ex: Example, out: Path) -> Path:
    """Routing: one headline of year y, scored by vintages y-1, y and 2024, with their scores s."""
    fig = plt.figure(figsize=(TW, 1.75))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, TW)
    ax.set_ylim(0, 1.75)
    ax.axis("off")
    day = pd.Timestamp(ex.date)
    yr = day.year
    lo, hi = 2012.6, 2025.4
    bx, bw, sx = 1.75, 2.95, TW - 0.05
    xs = lambda v: bx + (v - lo) / (hi - lo) * bw  # noqa: E731
    ax.text(0.02, 1.7, f"Example: {ex.company} ({ex.ticker}), {day:%B} {day.day}, {yr}:  “{ex.headline}”",
            fontsize=7.5, va="top", color=INK)
    ax.text(sx, 1.38, "score s", fontsize=7.5, ha="right", va="top", color=INK2, fontweight="bold")
    rows = [("y-1", f"Vintage {yr - 1} (y−1)", f"cannot know {yr}", yr - 1),
            ("y", f"Vintage {yr} (y)", "has read the news year", yr),
            ("2024", "Vintage 2024", "has read every year", 2024)]
    y = 1.12
    first = y
    for key, name, desc, end in rows:
        ax.text(0.02, y + 0.06, name, fontsize=7.5, fontweight="bold", va="center", color=INK)
        ax.text(0.02, y - 0.1, desc, fontsize=6.8, va="center", color=INK2)
        ax.add_patch(Rectangle((xs(lo), y - 0.07), xs(end + 1) - xs(lo), 0.14, fc=VINT[key][0], ec="none"))
        ax.text(sx, y, num(ex.scores[key], 2), fontsize=8.5, fontweight="bold", ha="right", va="center", color=INK)
        y -= 0.33
    axis_y = y + 0.14
    hx = xs(yr + (day.day_of_year - 1) / 365)
    ax.plot([hx, hx], [axis_y, first + 0.17], color=INK, lw=0.8, ls=(0, (3, 2)))
    ax.text(hx, first + 0.19, "headline", fontsize=6.8, ha="center", va="bottom", color=INK)
    ax.plot([xs(lo), xs(hi)], [axis_y, axis_y], color=AXIS, lw=0.7)
    for t in range(2014, 2025, 2):
        ax.plot([xs(t)] * 2, [axis_y - 0.025, axis_y + 0.025], color=AXIS, lw=0.7)
        ax.text(xs(t), axis_y - 0.05, str(t), fontsize=6.5, ha="center", va="top", color=INK2)
    return save(fig, out, "fig_design")


def fig_deciles(a: pd.DataFrame, out: Path) -> Path:
    d = a[(a["set"] == "all") & a["stat"].str.fullmatch(r"D\d+")].copy()
    d["k"] = d["stat"].str[1:].astype(int)
    fig, ax = plt.subplots(figsize=(TW, 2.45))
    dodge(ax, list(range(1, 11)), {lab: (col, d[d["contrast"] == k].set_index("k")[["mean", "lo", "hi"]])
                                   for k, (col, lab) in VINT.items()}, connect=True)
    ax.set_xticklabels([str(i) for i in range(1, 11)])
    ax.set_xlabel("News decile within the session (1 = worst news, 10 = best)")
    ax.set_ylabel("Next-session excess return (bp)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, borderaxespad=0.2,
              columnspacing=1.2, handletextpad=0.3)
    return save(fig, out, "fig_deciles")


def fig_cumulative(daily: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(TW, 2.2))
    for k in ("2024", "y", "y-1"):
        col, lab = VINT[k]
        ax.plot(daily.index, daily[f"cum_{k}"] / 100, color=col, lw=1.3 if k == "y-1" else 1.0, label=lab,
                zorder=4 if k == "y-1" else 3)
    zero_line(ax)
    ax.set_xlim(pd.Timestamp(f"{daily.index.min().year}-01-01"), daily.index.max() + pd.Timedelta(days=40))
    ax.xaxis.set_major_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("Summed daily spread (%)")
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], loc="upper left", frameon=False)
    return save(fig, out, "fig_cumulative")


def fig_sources(n, out: Path) -> Path:
    lm = n.lm.loc[["neg", "none", "pos"]]
    lo = min(n.deciles["lo"].min(), lm["lo"].min())
    hi = max(n.deciles["hi"].max(), lm["hi"].max())
    pad = 0.08 * (hi - lo)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TW, 2.05), sharey=True, gridspec_kw={"width_ratios": [3.2, 1]})
    interval_points(a1, n.deciles.index, n.deciles, BLUE, connect=True, ms=3.6, lw=1.4)
    interval_points(a2, np.arange(3), lm, GRAY, ms=3.6, lw=1.4)
    a1.set_xticks(range(1, 11))
    a1.set_xlabel("LLM news decile (vintage y−1)")
    a1.set_ylabel("Next-session excess return (bp)")
    a2.set_xticks(range(3), ["Neg.", "None", "Pos."])
    a2.set_xlim(-0.6, 2.6)
    a2.set_xlabel("2013 word-list tone")
    for ax in (a1, a2):
        ax.set_ylim(lo - pad, hi + pad)
        zero_line(ax)
    for ax, x, v in ((a1, 1, n.deciles.loc[1, "mean"]), (a2, 0, lm.loc["neg", "mean"])):
        ax.annotate(num(v), (x, v), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.5,
                    color=INK, fontweight="bold")
    fig.subplots_adjust(wspace=0.08)
    return save(fig, out, "fig_sources")


def fig_years(c: pd.DataFrame, out: Path) -> Path:
    years = sorted(c["year"].unique())
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(TW, 3.5), sharex=True)
    sp = c[(c["stat"] == "spread") & (c["set"] == "all")]
    dodge(a1, years, {lab.split(" (")[0]: (col, sp[sp["contrast"] == k].set_index("year")[["mean", "lo", "hi"]])
                      for k, (col, lab) in VINT.items()}, connect=False)
    a1.set_ylabel("Spread (bp)")
    a1.set_title("Spread, decile 10 minus decile 1, by year", loc="left")
    a1.legend(loc="upper left", ncol=3, frameon=False)
    g = c[c["contrast"].isna() & (c["set"] == "all")]
    dodge(a2, years, {lab: (col, g[g["stat"] == k].set_index("year")[["mean", "lo", "hi"]])
                      for k, (col, lab) in (("t2", (ORANGE, "y − (y−1)")), ("t3", (AQUA, "2024 − (y−1)")))},
          connect=False)
    a2.set_ylabel("Gap (bp)")
    a2.set_title("Gaps to vintage y−1, within sessions", loc="left")
    a2.set_xticklabels([str(y) for y in years])
    a2.legend(loc="lower left", ncol=2, frameon=False)
    fig.subplots_adjust(hspace=0.35)
    return save(fig, out, "fig_years")


def fig_months(d: pd.DataFrame, out: Path) -> Path:
    g = d[d["contrast"].isna()]
    fig, ax = plt.subplots(figsize=(TW, 2.0))
    dodge(ax, list(range(1, 13)), {lab: (col, g[g["stat"] == k].set_index("month")[["mean", "lo", "hi"]])
                                   for k, (col, lab) in (("t2", (ORANGE, "y − (y−1)")),
                                                         ("t3", (AQUA, "2024 − (y−1)")))}, connect=False)
    ax.set_xticklabels(MONTHS)
    ax.set_ylabel("Gap (bp)")
    ax.legend(loc="lower left", ncol=2, frameon=False)
    return save(fig, out, "fig_months")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=Path("data/results"))
    p.add_argument("--exposure", type=Path, default=Path("data/exposure/dind.csv"))
    p.add_argument("--out", type=Path, default=Path("report/figures"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    style()
    n = load_numbers(a.results, a.exposure)
    ex = example_scores()
    with plt.rc_context(RC):
        paths = [fig_design(ex, a.out), fig_deciles(pd.read_csv(a.results / "panel_a.csv"), a.out),
                 fig_cumulative(n.daily, a.out), fig_sources(n, a.out),
                 fig_years(pd.read_csv(a.results / "panel_c.csv"), a.out),
                 fig_months(pd.read_csv(a.results / "panel_d.csv"), a.out)]
    print("\n".join(str(q) for q in paths))


if __name__ == "__main__":
    main()
