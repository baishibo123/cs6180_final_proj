"""Figures for the report, slides and poster, drawn with matplotlib from data/results/*.csv.

Colors follow the entity: vintage y-1 blue, y orange, 2024 aqua. These are slots 1-3 of the dataviz reference palette,
which pass every colour-vision check on all pairs. The context arms reuse slots 1-3 under their own legend. The
dictionary baseline is gray. Text uses ink colours, never series colours.

Returns are in bp, and every interval is the 95% block-bootstrap interval of ADR-006. Each figure is written as SVG
(slides, poster), PDF (LaTeX report) and PNG at 200 dpi.

Usage (from the project root): .venv/bin/python -m pipeline.figures --results data/results --out docs/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#9a9a9a"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#7a7a7a"
VINTAGES = {"y-1": (BLUE, "Vintage y−1 (free of look-ahead)"), "y": (ORANGE, "Vintage y (knows the news year)"),
            "2024": (AQUA, "Vintage 2024 (knows every year)")}
ARMS = {"ctx_none": (BLUE, "No context"), "ctx_top5": (ORANGE, "Top-5 related headlines"),
        "ctx_placebo": (AQUA, "Five placebo headlines")}
GAPS = {"t2": (ORANGE, "Vintage y − vintage y−1"), "t3": (AQUA, "Vintage 2024 − vintage y−1")}
TEST_LABELS = {"t1": "1  Spread of vintage y−1", "t2": "2  Vintage y − vintage y−1",
               "t3": "3  Vintage 2024 − vintage y−1", "t4": "4  Top-5 context − placebo",
               "t5": "5  Top-5 context − no context", "t6": "6  Placebo − no context"}
SET_LABELS = {"all": "All firm-sessions", "no_price_move": "Without price-move headlines",
              "no_list": "Without list headlines", "no_tails": "Without low-price or extreme-move firm-sessions",
              "price_move_only": "Price-move headlines only", "list_only": "List headlines only"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
FORMATS = ("svg", "pdf", "png")


def style() -> None:
    """Quiet chart chrome: hairline y grid, no top or right spine, ink-coloured text, sans-serif type."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.titlelocation": "left", "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.frameon": False, "legend.fontsize": 12,
        "text.color": INK, "axes.unicode_minus": True, "svg.fonttype": "none", "pdf.fonttype": 42,
        "figure.facecolor": "white", "savefig.facecolor": "white"})


def heading(fig, title: str, sub: str | None = None, room: float = 0.0) -> float:
    """Title and subtitle at fixed distances (inches) from the top; returns the `top` for subplots_adjust, leaving
    `room` more inches for axes titles or legends that sit above the plot."""
    h = fig.get_size_inches()[1]
    fig.text(0.012, 1 - 0.15 / h, title, fontsize=19, fontweight="bold", color=INK, va="top")
    if sub:
        fig.text(0.012, 1 - 0.52 / h, sub, fontsize=13, color=INK2, va="top")
    return 1 - (0.95 + room) / h


def save(fig, out: Path, name: str) -> list[Path]:
    paths = []
    for fmt in FORMATS:
        p = out / f"{name}.{fmt}"
        fig.savefig(p, dpi=200 if fmt == "png" else None, bbox_inches="tight", pad_inches=0.15)
        paths.append(p)
    plt.close(fig)
    return paths


def _rows(df: pd.DataFrame, key: str) -> pd.DataFrame:
    return df.set_index(key)[["mean", "lo", "hi"]]


def zero_line(ax, axis: str = "y") -> None:
    """A zero rule, and round ticks (steps of 1, 2, 5 or 10 times a power of ten) on that axis."""
    (ax.axhline if axis == "y" else ax.axvline)(0, color=AXIS, lw=1.1, zorder=1)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))


def dodged(ax, cats: list, series: dict[str, tuple[str, pd.DataFrame]], connect: bool, width: float = 0.22) -> None:
    """Points with 95% intervals per category, one dodged series per entry (color, rows indexed by category)."""
    x = np.arange(len(cats), dtype=float)
    k = len(series)
    for j, (label, (color, d)) in enumerate(series.items()):
        d = d.reindex(cats)
        xs = x + (j - (k - 1) / 2) * width
        ax.vlines(xs, d["lo"], d["hi"], color=color, lw=2.2, alpha=0.45, zorder=2)
        if connect:
            ax.plot(xs, d["mean"], color=color, lw=1.8, alpha=0.9, zorder=3)
        ax.plot(xs, d["mean"], "o", color=color, ms=7, mec="white", mew=1.5, zorder=4, label=label)
    ax.set_xticks(x)
    zero_line(ax)


def forest(ax, rows: list[dict], xlabel: str, size: float = 12, scale: float = 1.0) -> None:
    """One row per dict (label, mean, lo, hi, color, strong, faint): interval, point, label left, value right.
    `size` is the value labels' font size; `scale` multiplies line widths and marker sizes (the poster uses 2.5)."""
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        if np.isnan(r["mean"]):
            continue
        alpha = 0.45 if r.get("faint") else 0.9
        ax.hlines(yi, r["lo"], r["hi"], color=r["color"], lw=(3 if r.get("strong") else 2.2) * scale, alpha=alpha,
                  zorder=2)
        ax.plot(r["mean"], yi, "o", color=r["color"], ms=(9 if r.get("strong") else 7) * scale, mec="white",
                mew=1.5 * scale, zorder=3)
        ax.text(1.02, yi, f"{r['mean']:.1f}  [{r['lo']:.1f}, {r['hi']:.1f}]".replace("-", "−"),
                transform=ax.get_yaxis_transform(), va="center", fontsize=size,
                color=INK if r.get("strong") else INK2)
    ax.set_yticks(y, [r["label"] for r in rows])
    for tick, r in zip(ax.get_yticklabels(), rows):
        tick.set_color(INK if r.get("strong") else INK2)
        tick.set_fontweight("bold" if r.get("strong") else "normal")
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    zero_line(ax, "x")
    ax.set_xlabel(xlabel)


def fig_deciles(a: pd.DataFrame, out: Path, set_name: str = "all", series=VINTAGES, name: str = "fig1_deciles",
                head: str = "Next-session excess return by news decile") -> list[Path]:
    d = a[(a["set"] == set_name) & a["stat"].str.fullmatch(r"D\d+")].copy()
    d["k"] = d["stat"].str[1:].astype(int)
    fig, ax = plt.subplots(figsize=(13, 7.2))
    top = heading(fig, head, "Mean over sessions, bp over SPY's same-session return; bars are 95% intervals")
    dodged(ax, list(range(1, 11)), {lab: (col, _rows(d[d["contrast"] == k], "k")) for k, (col, lab) in series.items()},
           connect=True)
    ax.set_xticklabels([str(i) for i in range(1, 11)])
    ax.set_xlabel("News decile within the session (1 = worst news, 10 = best)")
    ax.set_ylabel("Excess return (bp)")
    ax.legend(loc="lower right", ncol=1)
    fig.subplots_adjust(top=top)
    return save(fig, out, name)


def fig_cumulative(daily: pd.DataFrame, a: pd.DataFrame, out: Path, series=VINTAGES, name: str = "fig2_cumulative",
                   head: str = "Daily spread, decile 10 minus decile 1, summed over 2014–2023") -> list[Path]:
    sp = a[(a["set"] == "all") & (a["stat"] == "spread")].set_index("contrast")
    fig, ax = plt.subplots(figsize=(13, 7.2))
    top = heading(fig, head, "Cumulative sum of daily spreads in % (not compounded); legend: mean daily spread in bp")
    for k, (col, lab) in series.items():
        ax.plot(daily.index, daily[f"cum_{k}"] / 100, color=col, lw=1.6,
                label=f"{lab}: {sp.loc[k, 'mean']:.1f}".replace("-", "−"))
    zero_line(ax)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="x", visible=True)
    ax.set_ylabel("Cumulative spread (%)")
    ax.legend(loc="upper left")
    fig.subplots_adjust(top=top)
    return save(fig, out, name)


def fig_tests(tests: pd.DataFrame, out: Path) -> list[Path]:
    core = tests[tests["set"] == "all"].set_index("stat")
    fig, ax = plt.subplots(figsize=(13, 6))
    top = heading(fig, "The six tests fixed before returns were joined",
            "Mean over 2,507 sessions, bp; a test holds when its 95% interval excludes zero")
    forest(ax, [{"label": TEST_LABELS[t], "mean": core.loc[t, "mean"], "lo": core.loc[t, "lo"],
                 "hi": core.loc[t, "hi"], "color": INK, "strong": True} for t in TEST_LABELS],
           "Spread or difference of spreads (bp)")
    fig.subplots_adjust(top=top, right=0.82)
    paths = save(fig, out, "fig3a_tests")

    rows = []
    for t in TEST_LABELS:
        for k in ("all", "no_price_move", "no_list", "no_tails"):
            r = tests[(tests["set"] == k) & (tests["stat"] == t)].iloc[0]
            rows.append({"label": TEST_LABELS[t] if k == "all" else SET_LABELS[k], "mean": r["mean"], "lo": r["lo"],
                         "hi": r["hi"], "color": INK if k == "all" else GRAY, "strong": k == "all",
                         "faint": k != "all"})
    fig, ax = plt.subplots(figsize=(13, 12))
    top = heading(fig, "The six tests in every large comparison set",
            "All firm-sessions in bold; the other sets are described, not tested (ADR-006)")
    forest(ax, rows, "Spread or difference of spreads (bp)")
    fig.subplots_adjust(top=top, right=0.82)
    return paths + save(fig, out, "fig3b_tests_by_set")


def fig_by_year(c: pd.DataFrame, out: Path) -> list[Path]:
    years = sorted(c["year"].unique())
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 10.5), sharex=True)
    top = heading(fig, "By year (Panel C)", "Mean over the sessions of each year, bp; bars are 95% intervals",
                  room=0.35)
    sp = c[c["stat"] == "spread"]
    dodged(ax1, years, {lab.split(" (")[0]: (col, _rows(sp[sp["contrast"] == k], "year"))
                        for k, (col, lab) in VINTAGES.items()}, connect=False)
    ax1.set_title("Spread, decile 10 minus decile 1")
    ax1.set_ylabel("Spread (bp)")
    ax1.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3, borderaxespad=0.2)
    g = c[c["contrast"].isna()]
    dodged(ax2, years, {lab: (col, _rows(g[g["stat"] == k], "year"))
                        for k, (col, lab) in (("t2", (ORANGE, "y − (y−1)")), ("t3", (AQUA, "2024 − (y−1)")))},
           connect=False)
    ax2.set_title("Gaps to vintage y−1, within sessions")
    ax2.set_ylabel("Gap (bp)")
    ax2.set_xticklabels([str(y) for y in years])
    ax2.set_xlabel("Year of the session")
    ax2.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, borderaxespad=0.2)
    fig.subplots_adjust(top=top, hspace=0.3)
    return save(fig, out, "fig4_by_year")


def fig_by_month(d: pd.DataFrame, out: Path) -> list[Path]:
    g = d[d["contrast"].isna()]
    fig, ax = plt.subplots(figsize=(13, 7.2))
    top = heading(fig, "Gaps to vintage y−1 by calendar month (Panel D)",
            "Sessions of 2014–2023 pooled by month, bp; bars are 95% intervals")
    dodged(ax, list(range(1, 13)), {lab: (col, _rows(g[g["stat"] == k], "month")) for k, (col, lab) in GAPS.items()},
           connect=False)
    ax.set_xticklabels(MONTHS)
    ax.set_xlabel("Calendar month of the session")
    ax.set_ylabel("Gap (bp)")
    ax.legend(loc="lower left", ncol=2)
    fig.subplots_adjust(top=top)
    return save(fig, out, "fig5_by_month")


def fig_sets(a: pd.DataFrame, out: Path) -> list[Path]:
    d = a[a["stat"].str.fullmatch(r"D\d+")].copy()
    d["k"] = d["stat"].str[1:].astype(int)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True, sharey=True)
    top = heading(fig, "Decile curves in each large comparison set", "Mean excess return, bp; bars are 95% intervals",
                  room=0.65)
    for ax, k in zip(axes.flat, ("all", "no_price_move", "no_list", "no_tails")):
        dk = d[d["set"] == k]
        dodged(ax, list(range(1, 11)),
               {lab: (col, _rows(dk[dk["contrast"] == c], "k")) for c, (col, lab) in VINTAGES.items()}, connect=True)
        ax.set_xticklabels([str(i) for i in range(1, 11)])
        ax.set_title(SET_LABELS[k], fontsize=13)
    for ax in axes[1]:
        ax.set_xlabel("News decile")
    for ax in axes[:, 0]:
        ax.set_ylabel("Excess return (bp)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.012, 1 - 0.8 / 10), ncol=3)
    fig.subplots_adjust(top=top, hspace=0.25, wspace=0.08)
    return save(fig, out, "fig7_sets")


def fig_lm(lm: pd.DataFrame, out: Path) -> list[Path]:
    r = lm.set_index("stat")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.5), gridspec_kw={"height_ratios": [3, 3]})
    top = heading(fig, "Dictionary baseline: Loughran–McDonald lists as of the end of 2013",
            "Mean over 2,507 sessions, bp; bars are 95% intervals (ADR-007)", room=0.3)
    forest(ax1, [{"label": lab, "mean": r.loc[k, "mean"], "lo": r.loc[k, "lo"], "hi": r.loc[k, "hi"], "color": GRAY}
                 for k, lab in (("neg", "Negative tone"), ("none", "No list word, or balanced"),
                                ("pos", "Positive tone"))], "Excess return (bp)")
    ax1.set_title("Firm-sessions grouped by the sign of their dictionary tone")
    forest(ax2, [{"label": "Dictionary: positive − negative", "mean": r.loc["spread", "mean"],
                  "lo": r.loc["spread", "lo"], "hi": r.loc["spread", "hi"], "color": GRAY},
                 {"label": "Vintage y−1, same number of firms", "mean": r.loc["matched", "mean"],
                  "lo": r.loc["matched", "lo"], "hi": r.loc["matched", "hi"], "color": BLUE},
                 {"label": "Difference, LLM − dictionary", "mean": r.loc["diff", "mean"], "lo": r.loc["diff", "lo"],
                  "hi": r.loc["diff", "hi"], "color": INK, "strong": True}], "Spread (bp)")
    ax2.set_title("Spreads at the same breadth in each session")
    fig.subplots_adjust(top=top, right=0.82, hspace=0.6)
    return save(fig, out, "fig8_lm")


def fig_small_sets(small: pd.DataFrame, out: Path) -> list[Path]:
    rows = []
    for k in ("price_move_only", "list_only"):
        for c, (col, lab) in VINTAGES.items():
            r = small[(small["set"] == k) & (small["contrast"] == c)].iloc[0]
            rows.append({"label": f"{SET_LABELS[k]}: {lab.split(' (')[0]}", "mean": r["mean"], "lo": r["lo"],
                         "hi": r["hi"], "color": col})
    fig, ax = plt.subplots(figsize=(13, 6))
    top = heading(fig, "Small sets: upper half minus lower half of each session",
            "Sessions with at least 10 firm-sessions in the set, bp; compared only between vintages (ADR-006)")
    forest(ax, rows, "Half-spread (bp)")
    fig.subplots_adjust(top=top, right=0.82)
    return save(fig, out, "fig9_small_sets")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=Path("data/results"))
    p.add_argument("--out", type=Path, default=Path("docs/figures"))
    a = p.parse_args()
    r = a.results
    a.out.mkdir(parents=True, exist_ok=True)
    style()
    panel_a = pd.read_csv(r / "panel_a.csv")
    daily = pd.read_csv(r / "panel_b.csv", index_col="session", parse_dates=["session"])
    paths = []
    paths += fig_deciles(panel_a, a.out)
    paths += fig_cumulative(daily, panel_a, a.out)
    paths += fig_tests(pd.read_csv(r / "tests.csv"), a.out)
    paths += fig_by_year(pd.read_csv(r / "panel_c.csv"), a.out)
    paths += fig_by_month(pd.read_csv(r / "panel_d.csv"), a.out)
    paths += fig_deciles(panel_a, a.out, series=ARMS, name="fig6a_context_deciles",
                         head="Context arm: next-session excess return by news decile")
    paths += fig_cumulative(daily, panel_a, a.out, series=ARMS, name="fig6b_context_cumulative",
                            head="Context arm: daily spread, decile 10 minus decile 1, summed")
    paths += fig_sets(panel_a, a.out)
    paths += fig_lm(pd.read_csv(r / "lm.csv"), a.out)
    paths += fig_small_sets(pd.read_csv(r / "small_sets.csv"), a.out)
    print(f"{len(paths) // len(FORMATS)} figures x {len(FORMATS)} formats -> {a.out}")


if __name__ == "__main__":
    main()
