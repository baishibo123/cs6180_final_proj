"""Measure candidate `check_link` rules: does a headline name the firm it is tagged to?

Draws a random sample of 2014-2023 ticker-rows, keeps those whose ticker resolves to a common
stock in the point-in-time directory (ADR-012, nearest snapshot within 3 years), and tests:
  T  explicit ticker: "(XOM)", "(NYSE: XOM)", "NASDAQ:AAPL", "$AAPL"
  F  full core name: the point-in-time name without legal suffixes, e.g. "Exxon Mobil"
  W  distinctive first word of the core name, e.g. "Goldman" (>= 4 letters, starts fewer than
     3 company names in the directory, not on a short list of generic words)
  S  bare upper-case ticker token of 3+ letters in a title that is not all caps (diagnostic)
It also flags list-style headlines that name three or more tickers ("IWP, KR, VRTX, CCI").
Diagnostic only; the rule itself is decided in the check_link discussion.

Usage:
  python -I scripts/fnspid_link_check.py data/fnspid/nasdaq_exteral_data.csv data/reference/wayback \
      data/reference/nasdaqlisted_20261127.txt data/reference/otherlisted_20261127.txt 30000
"""
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import date

import pandas as pd

YEARS = [str(y) for y in range(2014, 2024)]
NOT_COMMON = [r"\bwarrants?\b", r"\brights?\b", r"\bpreferred\b|\bpreference\b", r"\bnotes?\b|\bdebentures?\b|\bbonds?\b",
              r"\betf\b|\betn\b|index fund|\bfund\b|ishares|powershares|proshares|spdr|exchange.traded|business development",
              r"common units|limited partner", r"\bunits?\b", r"depositar|depositor", r"beneficial interest",
              r"ordinary share|registered shares|subordinate voting", r"test stock|test security"]
COMMON = r"comm?m?o?n\s+st(?:oc|co)k|commn stock|common shares?|\bclass [a-z]\b|\bcapital stock\b"
GENERIC = {"general", "american", "united", "first", "national", "international", "global", "southern", "western",
           "eastern", "northern", "central", "pacific", "atlantic", "capital", "financial", "energy", "health", "bank",
           "royal", "great", "best", "target", "advanced", "applied", "digital", "smart", "home", "life", "star",
           "power", "data", "cloud", "open", "fresh", "natural", "golden", "gold", "silver", "real", "standard",
           "select", "premier", "liberty", "republic", "universal", "community", "citizens", "security", "service",
           "services", "industries", "technologies", "systems", "solutions", "resources", "partners", "realty"}
LEGAL = r"(?:,?\s+(?:inc\.?|incorporated|corporation|corp\.?|company|co\.?|ltd\.?|limited|plc|n\.v\.|s\.a\.|l\.p\.|llc|holdings?|group|the))+$"


def read_snapshot(path, kind):
    df = pd.read_csv(path, sep="|", dtype=str, keep_default_na=False, on_bad_lines="skip")
    df = df[~df[df.columns[0]].str.startswith("File Creation")]
    has_etf = "ETF" in df.columns
    for r in df.to_dict("records"):
        etf = has_etf and r.get("ETF") == "Y"
        if kind == "nasdaqlisted":
            yield r["Symbol"], r["Security Name"], etf, "Q"
        else:
            for key in {r.get("ACT Symbol", ""), r.get("NASDAQ Symbol", ""), r.get("CQS Symbol", "")}:
                if key:
                    yield key, r["Security Name"], etf, r.get("Exchange", "")


def is_common(name, etf, exch):
    low = name.lower()
    return (not etf and exch in {"Q", "N", "A"} and not any(re.search(p, low) for p in NOT_COMMON)
            and re.search(COMMON, low) is not None)


def core_name(name):
    """'Exxon Mobil Corporation Common Stock' -> 'Exxon Mobil'; 'Apple Inc. - Common Stock' -> 'Apple'."""
    n = re.split(r"\s+-\s+", name)[0]
    n = re.sub(r"\s+(?:class [a-z]\s+)?(?:new\s+)?(?:comm?m?o?n\s+st(?:oc|co)k|commn stock|common shares?|capital stock).*$",
               "", n, flags=re.I)
    n = re.sub(r"\s*\(the\)\s*$", "", n.strip(), flags=re.I)
    n = re.sub(LEGAL, "", n, flags=re.I)
    n = re.sub(r"\s*(?:&|\band)\s*$", "", n, flags=re.I)  # "Merck & Co., Inc." -> "Merck"
    return n.strip(" ,.")


def spellings(sym):
    return [sym, sym.replace("-", "."), sym.replace(".", "-")]


news_path, wayback_dir, today_nq, today_ot, n_sample = sys.argv[1:6]
entries = defaultdict(list)
files = [(os.path.join(wayback_dir, f), f.split("_")[0], date(int(f.split("_")[1][:4]), int(f.split("_")[1][4:6]), 1))
         for f in sorted(os.listdir(wayback_dir)) if re.fullmatch(r"(nasdaqlisted|otherlisted)_\d+\.txt", f)]
files += [(today_nq, "nasdaqlisted", date(2026, 11, 27)), (today_ot, "otherlisted", date(2026, 11, 27))]
for path, kind, d in files:
    for sym, name, etf, exch in read_snapshot(path, kind):
        entries[sym].append((d, name, etf, exch))
first_word_count = Counter()
for sym, es in entries.items():
    for name in {core_name(e[1]) for e in es}:
        if name:
            first_word_count[name.split()[0].lower()] += 1

parts = []
for chunk in pd.read_csv(news_path, usecols=["Date", "Article_title", "Stock_symbol"], dtype=str, chunksize=1_000_000):
    chunk = chunk.dropna()
    parts.append(chunk[chunk["Date"].str[:4].isin(YEARS)])
df = pd.concat(parts, ignore_index=True).sample(int(n_sample), random_state=0)
df["ticker"] = df["Stock_symbol"].str.strip().str.upper()
df["year"] = df["Date"].str[:4]


def resolve(sym, y):
    mid = date(int(y), 7, 1)
    cands = [e for c in spellings(sym) for e in entries.get(c, [])]
    if not cands:
        return None
    d, name, etf, exch = min(cands, key=lambda e: abs((e[0] - mid).days))
    return name if abs((d - mid).days) <= 3 * 365.25 and is_common(name, etf, exch) else None


df["pit_name"] = [resolve(s, y) for s, y in zip(df["ticker"], df["year"])]
print(f"sample {len(df):,} rows; resolved to point-in-time common stock: {df['pit_name'].notna().mean():.1%}")
df = df[df["pit_name"].notna()].copy()
df["core"] = df["pit_name"].map(core_name)


def rule_t(title, tk):
    alts = "|".join(re.escape(t) for t in {tk, tk.replace("-", "."), tk.replace("-", "/")})
    return re.search(rf"\(\s*(?:(?:NYSE|NASDAQ|Nasdaq|NYSEMKT|NYSE American|AMEX)\s*:\s*)?(?:{alts})\s*\)"
                     rf"|\b(?:NYSE|NASDAQ|Nasdaq|AMEX)\s*:\s*(?:{alts})\b|\$(?:{alts})\b", title) is not None


def rule_f(title, core):
    if not core:
        return False
    words = core.split()
    if len(words) == 1:  # single-word names: case-sensitive, and generic words never count
        return words[0].lower() not in GENERIC and re.search(
            rf"(?<![A-Za-z]){re.escape(words[0])}(?![A-Za-z])", title) is not None
    pat = r"\s*".join(re.escape(w) for w in words)
    return re.search(rf"(?<![A-Za-z]){pat}(?![A-Za-z])", title, flags=re.I) is not None


def rule_w(title, core):
    if not core:
        return False
    w = core.split()[0].strip(".,")
    if len(w) < 4 or w.lower() in GENERIC or first_word_count[w.lower()] >= 3:
        return False
    return re.search(rf"(?<![A-Za-z]){re.escape(w)}(?![A-Za-z])", title) is not None


def rule_s(title, tk):
    if len(tk) < 3 or title.upper() == title:
        return False
    return re.search(rf"(?<![A-Za-z$]){re.escape(tk)}(?![A-Za-z])", title) is not None


df["T"] = [rule_t(t, k) for t, k in zip(df["Article_title"], df["ticker"])]
df["F"] = [rule_f(t, c) for t, c in zip(df["Article_title"], df["core"])]
df["W"] = [rule_w(t, c) for t, c in zip(df["Article_title"], df["core"])]
df["S"] = [rule_s(t, k) for t, k in zip(df["Article_title"], df["ticker"])]
df["multi"] = df["Article_title"].str.contains(r"(?:\b[A-Z]{1,5}\b,\s*){2,}\b[A-Z]{1,5}\b", regex=True)
df["TF"] = df["T"] | df["F"]
df["TFW"] = df["TF"] | df["W"]
df["TFWS"] = df["TFW"] | df["S"]

pd.set_option("display.width", 200)
cols = ["T", "F", "W", "S", "TF", "TFW", "TFWS", "multi"]
print("\n== pass rate by rule (%), common-stock rows ==")
print((100 * df.groupby("year")[cols].mean()).round(1).to_string())
print("all  ", (100 * df[cols].mean()).round(1).to_dict())

pd.set_option("display.max_colwidth", 95)
show = ["ticker", "core", "Article_title"]
print("\n== passes only via W (distinctive first word) ==")
print(df[df["W"] & ~df["TF"]].sample(10, random_state=1)[show].to_string(index=False))
print("\n== passes only via S (bare ticker) ==")
print(df[df["S"] & ~df["TFW"]].sample(10, random_state=1)[show].to_string(index=False))
print("\n== fails every rule ==")
print(df[~df["TFWS"]].sample(15, random_state=1)[show].to_string(index=False))
print("\n== passes, but list-style headline ==")
print(df[df["TFW"] & df["multi"]].sample(6, random_state=1)[show].to_string(index=False))

# --- tag_price_move candidates: headlines that report the stock's own price move or a price list.
MOVE_VERB = r"(?:spik|jump|surg|soar|rise|rising|rose|climb|rall|gain|fall|fell|drop|plung|sink|sank|slid|slump|tumbl|crater|trad(?:e|es|ing) (?:higher|lower|up|down)|(?:are |is )?(?:up|down|higher|lower) \d)"
PRICE_MOVE = {
    "list": r"\bstocks? (?:moving|that hit|to watch today)\b|\bbiggest (?:movers|mid-day|gainers|losers)\b|\bmid-day (?:gainers|losers)\b"
            r"|\bmarket update\b|\b(?:pre-market|premarket|after-hours|after hours) (?:movers|session|most active)\b|\bmost active\b"
            r"|\btop (?:gainers|losers)\b|\b(?:gainers|losers) (?:and|&) (?:gainers|losers)\b",
    "new_high_low": r"\b52-week (?:high|low)s?\b|\b(?:12|twelve)-month (?:high|low)\b|\ball-time high\b|\b(?:new|record) (?:high|low)\b",
    "single_move": rf"\b(?:shares?|stock)\s+(?:of\s+\S+\s+)?{MOVE_VERB}\w*|\bstock moves\b|\b(?:up|down) \d+(?:\.\d+)?%"
                   r"|\bwhy (?:is |are )?.{1,40}\b(?:stock|shares) (?:up|down|higher|lower|soaring|sinking|falling|rising|jumping|plunging)\b",
    "technical": r"\bcross(?:es|ed)? (?:above|below)\b|\b(?:oversold|overbought)\b|\b\d+-day moving average\b|\bgolden cross\b|\bdeath cross\b",
}
low_title = df["Article_title"].str.lower()
for k, pat in PRICE_MOVE.items():
    df[f"pm_{k}"] = low_title.str.contains(pat, regex=True)
df["price_move"] = df[[f"pm_{k}" for k in PRICE_MOVE]].any(axis=1)
kept = df[df["TFWS"]]
pm_cols = [f"pm_{k}" for k in PRICE_MOVE] + ["price_move"]
print("\n== tag_price_move candidates among rows passing check_link (%) ==")
print((100 * kept.groupby("year")[pm_cols].mean()).round(1).to_string())
print("all  ", (100 * kept[pm_cols].mean()).round(1).to_dict())
print("\n== tagged as price move (random 20) ==")
print(kept[kept["price_move"]].sample(20, random_state=2)[show].to_string(index=False))
print("\n== not tagged, but mentions shares/stock (random 12) ==")
cand = kept[~kept["price_move"] & low_title.loc[kept.index].str.contains(r"\bshares?\b|\bstock\b")]
print(cand.sample(12, random_state=2)[show].to_string(index=False))
