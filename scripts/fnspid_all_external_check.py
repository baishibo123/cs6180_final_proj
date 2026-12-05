"""Check FNSPID's All_external.csv as a timestamped news source.

Reports (a) rows and ticker-rows per year, (b) clock-time precision per year and URL host,
(c) top URL hosts and publishers per year and Cyrillic titles per host, (d) distinct tickers
and URL fan-out per year, (e) a timezone check, (f) US Eastern time buckets of ticker-rows,
and (g) overlap with nasdaq_exteral_data.csv for 2014-2020. It also checks UTF-8 validity,
malformed lines, Date formats, duplicate rows and whether one URL carries one timestamp.

Timezone check (e). Rows whose clock reads exactly 00:00:00 carry no time of day and are left
out of every clock test. Two tests, neither trusting the "UTC" label:
  1. Per host, the recorded-hour histogram of EST dates is compared with that of EDT dates.
     A shift of +1 hour means the recorded clock is a fixed UTC offset; 0 means it follows
     US daylight saving time.
  2. Title groups whose US Eastern publication window is fixed by what they report (e.g.
     "... Stocks Moving In Friday's Pre-Market Session" must appear before 09:30 ET). For EDT
     and EST dates separately, the whole-hour offset o with ET = recorded clock + o that puts
     the most articles inside their window is fitted per host, over all years and per year.
(f) converts each host's timed ticker-rows with that host's all-years fit (any host without a
fit: the UTC label at face value) and prints the face-value result for comparison.
(g) matches (ticker, recorded date, title) triples in both directions and compares the full
Date value of timed All_external rows with their nasdaq-file matches.

Usage: python3 -I scripts/fnspid_all_external_check.py data/fnspid/All_external.csv \
    data/fnspid/nasdaq_exteral_data.csv
"""
import codecs
import re
import sys
import warnings
from collections import Counter

import numpy as np
import pandas as pd

ext_path, nasdaq_path = sys.argv[1], sys.argv[2]
COLS = ["Date", "Article_title", "Stock_symbol", "Url", "Publisher"]
CHUNK = 500_000
H = pd.Timedelta(hours=1)
NY = "America/New_York"
MAX_FAN = 10
OVERLAP_YEARS = list(range(2014, 2021))
HOST_RE = r"^[a-z][a-z0-9+.\-]*://([^/?#:@]+)"
NASDAQ_HOST_RE = r"(?:^|\.)nasdaq\.com$"
BZ, RT = "www.benzinga.com", "www.reuters.com"
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
US_STOCKS = r"^US STOCKS(?: SNAPSHOT)?-"
MOVES = r"(?:up|down|higher|lower|flat|mixed|firmer|weaker)"

# name: (host, title regex, window start, window end). The window is in US Eastern minutes after
# midnight, [start, end), and wraps past midnight when start > end.
TZ_GROUPS = {
    "bz_pre_market_session": (BZ, r"stocks moving in .*pre-market session", 240, 570),
    "bz_mid_day_session": (BZ, r"stocks moving in .*mid-day session", 570, 960),
    "bz_after_hours_session": (BZ, r"stocks moving in .*after-hours session", 960, 1440),
    "bz_52_week_highs_lows": (BZ, r"52-week (?:highs|lows)", 570, 960),
    "bz_mid_day_gainers_losers": (BZ, r"biggest mid-day (?:gainers|losers)", 570, 960),
    "bz_mid_afternoon_update": (BZ, r"mid-afternoon market update", 720, 960),
    "bz_premarket_gainers_losers": (BZ, r"top pre-?market (?:nasdaq )?(?:gainers|losers)", 240, 570),
    "bz_biggest_movers_from": (BZ, r"biggest movers from", 960, 570),
    "rt_us_stocks_close": (RT, US_STOCKS + rf".*\b(?:ends|ended|closes|closed|end {MOVES}|close {MOVES})\b",
                           960, 1440),
    "rt_us_stocks_open": (RT, US_STOCKS + rf".*\b(?:opens|opened|(?<!to )open {MOVES})\b", 570, 720),
    "rt_us_stocks_set_to_open": (RT, US_STOCKS + r".*\bset to (?:open|start)\b", 0, 570),
    "rt_sp_futures_vs_fair_value": (RT, r"s&p;? futures vs fair value", 0, 570),
    "rt_european_futures_open": (RT, r"european stock index futures (?:point|signal)", 960, 240),
}
# Groups whose title weekday is the publication day ("Friday's Pre-Market Session", "Highs On Friday").
WEEKDAY_GROUPS = ["bz_pre_market_session", "bz_mid_day_session", "bz_after_hours_session",
                  "bz_52_week_highs_lows", "bz_mid_day_gainers_losers"]
OFFSETS = range(-14, 15)
MIN_N = 10
FACE_VALUE = (-4, -5)  # (EDT offset, EST offset): the "UTC" label taken at face value
NAMED = {"UTC as labeled": FACE_VALUE, "ET wall clock": (0, 0)}


def hash_cols(**cols):
    return pd.util.hash_pandas_object(pd.DataFrame(cols), index=False).to_numpy()


def is_dst(ts):
    """US Eastern daylight saving time in effect at noon of the recorded calendar date."""
    noon = ts.dt.normalize() + 12 * H
    off = noon - noon.dt.tz_localize(NY).dt.tz_convert("UTC").dt.tz_localize(None)
    return (off == -4 * H).to_numpy()


def to_et(ts, dst, o_dst, o_std):
    return ts + pd.to_timedelta(np.where(dst, o_dst, o_std), unit="h")


def in_window(frame, o_dst, o_std):
    et = to_et(frame["ts"], frame["dst"].to_numpy(), o_dst, o_std)
    mins = (et.dt.hour * 60 + et.dt.minute).to_numpy()
    lo, hi = frame["lo"].to_numpy(), frame["hi"].to_numpy()
    return np.where(lo < hi, (mins >= lo) & (mins < hi), (mins >= lo) | (mins < hi))


def describe(o_dst, o_std):
    if o_dst - o_std == 1:
        return f"fixed offset UTC{-(o_std + 5):+d} (no DST)"
    if o_dst == o_std:
        return f"US Eastern wall clock {-o_std:+d}h (follows DST)"
    return "no single-zone reading"


def pct(num, den):
    return round(100 * float(num) / den, 1) if den else float("nan")


pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_colwidth", 90)

# ---- 0. byte-level checks -------------------------------------------------------------------
n_bad_utf8 = [0]


def _count_bad(exc):
    n_bad_utf8[0] += 1
    return ("\ufffd", exc.end)


codecs.register_error("count_bad", _count_bad)
dec = codecs.getincrementaldecoder("utf-8")(errors="count_bad")
n_bytes = n_nul = n_cr = n_fffd = 0
with open(ext_path, "rb") as f:
    while block := f.read(1 << 26):
        n_bytes += len(block)
        n_nul += block.count(b"\x00")
        n_cr += block.count(b"\r")
        n_fffd += block.count(b"\xef\xbf\xbd")
        dec.decode(block)
    dec.decode(b"", final=True)
print(f"bytes {n_bytes:,}; invalid UTF-8 sequences {n_bad_utf8[0]:,}; NUL bytes {n_nul:,}; "
      f"CR bytes {n_cr:,}; literal U+FFFD {n_fffd:,}")
print(f"header: {pd.read_csv(ext_path, nrows=0).columns.tolist()}")

# ---- 1. one pass over All_external ----------------------------------------------------------
yr_rows, yr_tick, yr_timed, yr_sec, yr_tick_timed = Counter(), Counter(), Counter(), Counter(), Counter()
host_rows, host_timed, host_sec, host_cyr, host_tick = Counter(), Counter(), Counter(), Counter(), Counter()
yr_host, yr_pub, sym_year, host_year_timed, host_season_hour = Counter(), Counter(), Counter(), Counter(), Counter()
odd_dates, odd_samples = 0, []
n_moji = n_cyr = n_rows = 0
host_ids = {}
tick_parts, key_parts, tz_parts, ov_parts = [], [], [], []

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    reader = pd.read_csv(ext_path, usecols=COLS, dtype=str, chunksize=CHUNK, on_bad_lines="warn")
    for chunk in reader:
        n_rows += len(chunk)
        raw = chunk["Date"]
        ts = pd.to_datetime(raw, format="%Y-%m-%d %H:%M:%S UTC", errors="coerce").astype("datetime64[s]")
        bad = ts.isna()
        if bad.any():
            odd_dates += int(bad.sum())
            odd_samples.extend(repr(v)[:80] for v in raw[bad].head(3))
        year = ts.dt.year.fillna(-1).astype("int16")
        hour = ts.dt.hour.fillna(-1).astype("int8")
        timed = ~bad & ((ts.dt.hour != 0) | (ts.dt.minute != 0) | (ts.dt.second != 0))
        sec_nz = ~bad & (ts.dt.second != 0)
        dst = is_dst(ts)
        sym = chunk["Stock_symbol"].str.strip().str.upper()
        has_t = (sym.notna() & (sym != "")).to_numpy()
        url = chunk["Url"]
        host = url.str.strip().str.lower().str.extract(HOST_RE, expand=False).fillna("<no host>")
        pub = chunk["Publisher"].str.strip().replace("", "<empty>").fillna("<NA>")
        title = chunk["Article_title"]
        cyr = title.str.contains("[\u0400-\u04ff]", regex=True, na=False)
        n_cyr += int(cyr.sum())
        n_moji += int(title.str.contains("\u00e2\u20ac", regex=False, na=False).sum())

        yr_rows.update(year.value_counts().to_dict())
        yr_tick.update(year[has_t].value_counts().to_dict())
        yr_timed.update(year[timed].value_counts().to_dict())
        yr_sec.update(year[sec_nz].value_counts().to_dict())
        yr_tick_timed.update(year[timed & has_t].value_counts().to_dict())
        host_rows.update(host.value_counts().to_dict())
        host_timed.update(host[timed].value_counts().to_dict())
        host_sec.update(host[sec_nz].value_counts().to_dict())
        host_cyr.update(host[cyr].value_counts().to_dict())
        host_tick.update(host[has_t].value_counts().to_dict())
        yr_host.update(pd.DataFrame({"y": year, "h": host}).value_counts().to_dict())
        yr_pub.update(pd.DataFrame({"y": year, "p": pub}).value_counts().to_dict())
        sym_year.update(pd.DataFrame({"s": sym[has_t], "y": year[has_t]}).value_counts().to_dict())
        host_year_timed.update(pd.DataFrame({"h": host, "y": year, "t": timed}).value_counts().to_dict())
        host_season_hour.update(pd.DataFrame({"h": host[timed], "d": dst[timed.to_numpy()],
                                              "hr": hour[timed]}).value_counts().to_dict())

        codes, uniq = pd.factorize(host)
        gid = np.array([host_ids.setdefault(u, len(host_ids)) for u in uniq], dtype=np.int32)
        key_parts.append(hash_cols(d=raw, t=title, s=chunk["Stock_symbol"], u=url))
        tick_parts.append(pd.DataFrame({
            "ts": ts[has_t].to_numpy(),
            "dst": dst[has_t],
            "year": year[has_t].to_numpy(),
            "host": gid[codes[has_t]],
            "url_h": pd.util.hash_pandas_object(url[has_t], index=False).to_numpy(),
            "sym_h": pd.util.hash_pandas_object(sym[has_t], index=False).to_numpy(),
            "url_na": url[has_t].isna().to_numpy(),
            "timed": timed[has_t].to_numpy(),
        }))

        for g, (g_host, pattern, lo, hi) in TZ_GROUPS.items():
            on_host = (host == g_host).to_numpy() & ~bad.to_numpy()
            m = np.zeros(len(chunk), dtype=bool)
            m[on_host] = title[on_host].str.contains(pattern, case=False, regex=True, na=False).to_numpy()
            if m.any():
                tz_parts.append(pd.DataFrame({"group": g, "host": g_host, "lo": lo, "hi": hi,
                                              "ts": ts[m], "dst": dst[m], "timed": timed[m],
                                              "url": url[m], "title": title[m]}))

        ov = has_t & year.isin(OVERLAP_YEARS).to_numpy()
        if ov.any():
            t_ov, s_ov = title[ov].fillna(""), sym[ov]
            t_norm = t_ov.str.casefold().str.replace(r"\s+", " ", regex=True).str.strip()
            ov_parts.append(pd.DataFrame({
                "year": year[ov].to_numpy(),
                "k": hash_cols(s=s_ov, t=t_ov),
                "kn": hash_cols(s=s_ov, t=t_norm),
                "d": ts[ov].to_numpy().astype("datetime64[D]").astype(np.int32),
                "ts": ts[ov].to_numpy(),
                "timed": timed[ov].to_numpy(),
                "nasdaq_host": host[ov].str.contains(NASDAQ_HOST_RE, regex=True).to_numpy(),
            }))

parser_warn = [str(w.message).strip() for w in caught if issubclass(w.category, pd.errors.ParserWarning)]
other_warn = Counter(f"{w.category.__name__}: {str(w.message)[:100]}" for w in caught
                     if not issubclass(w.category, pd.errors.ParserWarning))
bad_lines = [ln for msg in parser_warn for ln in msg.splitlines() if ln.startswith("Skipping line")]
print(f"\nparsed rows {n_rows:,}; malformed lines skipped {len(bad_lines):,}; other warnings {dict(other_warn)}")
for ln in bad_lines[:10]:
    print(f"  {ln}")
print(f"Date not matching 'YYYY-mm-dd HH:MM:SS UTC' (incl. empty): {odd_dates:,}; samples {odd_samples[:10]}")
print(f"titles containing the mojibake pair U+00E2 U+20AC: {n_moji:,}")

tk = pd.concat(tick_parts, ignore_index=True)
del tick_parts
keys = np.concatenate(key_parts)
del key_parts
id_host = {v: k for k, v in host_ids.items()}
years = sorted(y for y in yr_rows if y >= 0)
tk_host = tk["host"].map(id_host)

# ---- (a) + (b) per year ---------------------------------------------------------------------
print("\n== (a)+(b) per year: rows, ticker-rows, clock precision (year -1 = unparseable Date) ==")
per_year = pd.DataFrame({
    "rows": pd.Series(yr_rows),
    "ticker_rows": pd.Series(yr_tick),
    "pct_clock_not_midnight": pd.Series({y: pct(yr_timed[y], yr_rows[y]) for y in yr_rows}),
    "pct_seconds_nonzero": pd.Series({y: pct(yr_sec[y], yr_rows[y]) for y in yr_rows}),
    "pct_ticker_rows_not_midnight": pd.Series({y: pct(yr_tick_timed[y], yr_tick[y]) for y in yr_rows}),
}).fillna(0).sort_index()
per_year[["rows", "ticker_rows"]] = per_year[["rows", "ticker_rows"]].astype(int)
print(per_year.to_string())
print(f"total rows {sum(yr_rows.values()):,}, ticker-rows {sum(yr_tick.values()):,}, "
      f"clock not midnight: rows {pct(sum(yr_timed.values()), sum(yr_rows.values()))}%, "
      f"ticker-rows {pct(sum(yr_tick_timed.values()), sum(yr_tick.values()))}%")

# ---- (b) + (c) per host ---------------------------------------------------------------------
per_host = pd.DataFrame({
    "rows": pd.Series(host_rows),
    "ticker_rows": pd.Series(host_tick),
    "pct_clock_not_midnight": pd.Series({h: pct(host_timed[h], n) for h, n in host_rows.items()}),
    "pct_seconds_nonzero": pd.Series({h: pct(host_sec[h], n) for h, n in host_rows.items()}),
    "pct_cyrillic_title": pd.Series({h: pct(host_cyr[h], n) for h, n in host_rows.items()}),
}).fillna(0).sort_values("rows", ascending=False)
per_host[["rows", "ticker_rows"]] = per_host[["rows", "ticker_rows"]].astype(int)
print(f"\n== (b)+(c) per URL host, top 25 of {len(per_host):,} hosts ==")
print(per_host.head(25).to_string())
print(f"\nCyrillic titles overall: {n_cyr:,} ({pct(n_cyr, n_rows)}%); hosts with most Cyrillic titles:")
print(pd.Series(host_cyr).sort_values(ascending=False).head(8).to_string())
hyt = pd.Series(host_year_timed).rename_axis(["host", "year", "timed"]).unstack("timed", fill_value=0)
timed_hosts = [h for h in per_host.index if host_timed[h] > 0]
print(f"\n% of rows with clock not 00:00:00, per year, for hosts with any such rows ({timed_hosts}):")
tab = {h: (100 * hyt.loc[h, True] / hyt.loc[h].sum(axis=1)).round(1) for h in timed_hosts}
tab_n = {f"{h} rows": hyt.loc[h].sum(axis=1) for h in timed_hosts}
print(pd.DataFrame({**tab, **tab_n}).fillna(0).sort_index().to_string())

# ---- (c) top hosts and publishers per year --------------------------------------------------
for label, counter in (("URL hosts", yr_host), ("Publishers", yr_pub)):
    print(f"\n== (c) top 10 {label} per year (% of that year's rows) ==")
    s = pd.Series(counter)
    for y in years:
        top = s.loc[y].sort_values(ascending=False).head(10)
        print(f"{y} (n={yr_rows[y]:,}): " + ", ".join(f"{k} {pct(v, yr_rows[y])}" for k, v in top.items()))

# ---- (d) distinct tickers and URL fan-out ---------------------------------------------------
has_url = ~tk["url_na"]
fan = tk[has_url].groupby("url_h")["sym_h"].nunique()
tk["fan"] = tk["url_h"].map(fan).where(has_url)
n_tickers_year = Counter(y for (_, y) in sym_year)
g = tk[has_url].groupby("year")
fan_tab = pd.DataFrame({
    "distinct_tickers": pd.Series(n_tickers_year),
    "ticker_rows_with_url": g.size(),
    "distinct_urls": g["url_h"].nunique(),
    f"pct_ticker_rows_url_fan>{MAX_FAN}": g["fan"].apply(lambda s: pct((s > MAX_FAN).sum(), len(s))),
    "median_fan": g["fan"].median(),
}).sort_index()
print(f"\n== (d) distinct tickers and URL fan-out per year (fan = distinct tickers per URL, whole file) ==")
print(fan_tab.to_string())
print(f"all years: distinct tickers {len({s for (s, _) in sym_year}):,}; ticker-rows without URL "
      f"{int((~has_url).sum()):,}; pct ticker-rows with fan>{MAX_FAN}: "
      f"{pct((tk['fan'] > MAX_FAN).sum(), int(has_url.sum()))}")
print("pct ticker-rows with fan>10, by host (top 8 hosts by ticker-rows):")
fh = tk[has_url].groupby(tk_host[has_url])["fan"].agg(rows="size", pct_fan_gt_10=lambda s: pct((s > MAX_FAN).sum(), len(s)))
print(fh.sort_values("rows", ascending=False).head(8).to_string())

# ---- duplicates, per-URL timestamps, and where Benzinga's clock times sit --------------------
n_dup = int(pd.Series(keys).duplicated().sum())
n_dup_su = int(tk[has_url].duplicated(["url_h", "sym_h"]).sum())
per_url = tk[has_url].groupby("url_h").agg(n=("ts", "size"), n_ts=("ts", "nunique"), n_timed=("timed", "sum"))
multi = per_url[per_url["n"] > 1]
mixed = (multi["n_timed"] > 0) & (multi["n_timed"] < multi["n"])
all_timed = multi[multi["n_timed"] == multi["n"]]
all_midnight = multi[multi["n_timed"] == 0]
print(f"\nduplicate rows on (Date, title, ticker, Url): {n_dup:,} ({pct(n_dup, len(keys))}% of rows)")
print(f"duplicate (ticker, Url) among ticker-rows: {n_dup_su:,} ({pct(n_dup_su, int(has_url.sum()))}%)")
print(f"URLs with >1 ticker-row: {len(multi):,}; with >1 distinct Date value: {int((multi['n_ts'] > 1).sum()):,}; "
      f"mixing a 00:00:00 row and a timed row: {int(mixed.sum()):,}; all rows timed: {len(all_timed):,}, "
      f"of which >1 distinct Date value: {int((all_timed['n_ts'] > 1).sum()):,}; all rows 00:00:00: "
      f"{len(all_midnight):,}, of which >1 distinct date: {int((all_midnight['n_ts'] > 1).sum()):,}")
bz = tk[(tk_host == BZ) & tk["ts"].notna()]
per_sym = bz.groupby("sym_h")["timed"].sum()
print(f"\n{BZ}: ticker-rows {len(bz):,}, timed {int(bz['timed'].sum()):,}, tickers {len(per_sym):,}; "
      f"timed rows per ticker: {per_sym.value_counts().sort_index().to_dict()}")
day = bz["ts"].dt.normalize()
span = pd.DataFrame({"first_timed": day[bz["timed"]].groupby(bz["sym_h"][bz["timed"]]).min(),
                     "last_midnight": day[~bz["timed"]].groupby(bz["sym_h"][~bz["timed"]]).max()}).dropna()
print(f"tickers with both kinds: {len(span):,}; earliest timed date >= latest 00:00:00 date: "
      f"{int((span['first_timed'] >= span['last_midnight']).sum()):,} ({pct((span['first_timed'] >= span['last_midnight']).sum(), len(span))}%)")

# ---- (e) timezone check ---------------------------------------------------------------------
print("\n== (e1) recorded-hour histogram, EDT dates vs EST dates, % of each host's timed rows ==")
hs = pd.Series(host_season_hour).rename_axis(["host", "dst", "hour"])
for h in timed_hosts:
    m = hs.loc[h].unstack("dst", fill_value=0).reindex(range(24), fill_value=0)
    edt, est = m.get(True, pd.Series(0, index=m.index)), m.get(False, pd.Series(0, index=m.index))
    corr = {d: round(float(np.corrcoef(np.roll(edt.to_numpy(), d), est.to_numpy())[0, 1]), 3) for d in range(-3, 4)}
    best_d = max(corr, key=corr.get)
    print(f"\n{h}: timed rows EDT {int(edt.sum()):,}, EST {int(est.sum()):,}; corr(EST, EDT shifted by d hours) "
          f"{corr}; best d={best_d:+d}")
    print(pd.DataFrame({"EDT": (100 * edt / edt.sum()).round(1), "EST": (100 * est / est.sum()).round(1)}).T.to_string())

tz = pd.concat(tz_parts, ignore_index=True)
tz["dedup"] = tz["url"].fillna(tz["title"] + "|" + tz["ts"].astype(str))
tz = tz.drop_duplicates(["group", "dedup"]).reset_index(drop=True)
tz["season"] = np.where(tz["dst"], "EDT", "EST")
tz["year"] = tz["ts"].dt.year
print("\n== (e2) title groups (unique articles; window in US Eastern time) ==")
for g, (g_host, pattern, lo, hi) in TZ_GROUPS.items():
    sub = tz[tz["group"] == g]
    st = sub[sub["timed"]]
    yrs = f"{st['year'].min()}-{st['year'].max()}" if len(st) else "-"
    print(f"{g}: /{pattern}/ window {lo // 60:02d}:{lo % 60:02d}-{hi // 60:02d}:{hi % 60:02d}; articles {len(sub):,}, "
          f"timed {len(st):,} (EDT {int(st['dst'].sum()):,}, EST {int((~st['dst']).sum()):,}, years {yrs})")
tzt = tz[tz["timed"]].reset_index(drop=True)
for h in (BZ, RT):
    sub = tzt[tzt["host"] == h]
    print(f"\n{h}: recorded hour of timed articles, by group and season")
    print(pd.crosstab(sub["ts"].dt.hour, [sub["group"], sub["season"]]).to_string())

def fit_season(s, pooled):
    """Rank whole-hour offsets o (ET = recorded + o) for one season's timed articles.

    Score: % inside the window, averaged over groups with >= MIN_N articles, or pooled.
    """
    if not pooled:
        n = s["group"].value_counts()
        s = s[s["group"].isin(n[n >= MIN_N].index)]
    if s.empty:
        return None
    rows = []
    for o in OFFSETS:
        hit = pd.Series(in_window(s, o, o), index=s.index)
        r = hit.groupby(s["group"]).mean() * 100
        rows.append({"o": o, "score": round(hit.mean() * 100 if pooled else r.mean(), 1), **r.round(1).to_dict()})
    return pd.DataFrame(rows).sort_values(["score", "o"], ascending=[False, True]).reset_index(drop=True)


def top_offsets(res):
    top = sorted(res.loc[res["score"] == res["score"].iloc[0], "o"])
    if len(top) == 1:
        return str(top[0])
    return f"{top[0]}..{top[-1]}" if top[-1] - top[0] == len(top) - 1 else ",".join(map(str, top))


fits = {}
for h in (BZ, RT):
    sub = tzt[tzt["host"] == h]
    print(f"\n{h}, all years: top 3 offsets o per season (score = mean % inside window over groups "
          f"with >= {MIN_N} articles)")
    best = {}
    for season in ("EDT", "EST"):
        res = fit_season(sub[sub["season"] == season], pooled=False)
        if res is None:
            print(f"  {season}: no group with >= {MIN_N} articles")
            continue
        print(res.head(3).assign(season=season).to_string(index=False))
        if res["score"].iloc[0] == res["score"].iloc[1]:
            print(f"  note: {season} top score tied for o = {top_offsets(res)}; the smallest is used")
        best[season] = int(res["o"].iloc[0])
    if len(best) == 2:
        fits[h] = (best["EDT"], best["EST"])
        print(f"{h} fit, all years: ET = recorded {best['EDT']:+d}h on EDT dates, {best['EST']:+d}h on EST "
              f"dates -> {describe(*fits[h])}")
    per_year = []
    for y, sy in sub.groupby("year"):
        row = {"year": y}
        for season in ("EDT", "EST"):
            ss = sy[sy["season"] == season]
            res = fit_season(ss, pooled=True)
            row[f"{season}_articles"] = len(ss)
            row[f"{season}_best_o"] = top_offsets(res) if res is not None else "-"
            row[f"{season}_pct_in_window"] = res["score"].iloc[0] if res is not None else float("nan")
        per_year.append(row)
    print(f"{h}, per year: best o per season (pooled % inside window; tied offsets listed)")
    print(pd.DataFrame(per_year).set_index("year").to_string())

print("\n% of timed group articles inside their window, per host and year, under named readings:")
for h in fits:
    sub = tzt[tzt["host"] == h]
    readings = {**NAMED, f"all-years fit {fits[h]}": fits[h]}
    tab = pd.DataFrame({name: pd.Series(in_window(sub, *o), index=sub.index) for name, o in readings.items()})
    out = (tab.groupby(sub["year"]).mean() * 100).round(1)
    out["articles"] = sub.groupby("year").size()
    out.loc["all"] = list((tab.mean() * 100).round(1)) + [len(sub)]
    print(f"{h}\n{out.to_string()}")

print("\n% inside window by group under each host's fit:")
tzt["in_fit"] = False
for h in fits:
    m = (tzt["host"] == h).to_numpy()
    tzt.loc[m, "in_fit"] = in_window(tzt[m], *fits[h])
print((tzt.groupby(["group", "season"])["in_fit"].agg(["size", "mean"]).assign(mean=lambda x: (100 * x["mean"]).round(1))
       .unstack("season").to_string()))

wd = tz[tz["group"].isin(WEEKDAY_GROUPS)].copy()
wd["title_wd"] = wd["title"].str.lower().str.extract(r"\b(" + "|".join(WEEKDAYS) + r")\b", expand=False).map(
    {d: i for i, d in enumerate(WEEKDAYS)})
wd = wd.dropna(subset=["title_wd"])
rec_lag = (wd["ts"].dt.day_of_week - wd["title_wd"]) % 7
et_lag = (to_et(wd["ts"], wd["dst"].to_numpy(), *fits[BZ]).dt.day_of_week - wd["title_wd"]) % 7
lab = {0: "same day", 1: "recorded 1 day later", 6: "recorded 1 day earlier"}
print(f"\nweekday named in title vs recorded date, {BZ} groups {WEEKDAY_GROUPS}:")
print(pd.crosstab(np.where(wd["timed"], "timed", "00:00:00"), rec_lag.map(lab).fillna("other").to_numpy(),
                  rownames=["clock"], colnames=["recorded date vs title weekday"], margins=True).to_string())
print(f"timed rows, weekday of the ET date under the fit: "
      f"{et_lag[wd['timed']].map(lab).fillna('other').value_counts().to_dict()}")

# ---- (f) Eastern-time buckets of ticker-rows ------------------------------------------------
BUCKETS = ["<09:00", "09:00-09:30", "09:30-16:00", ">=16:00", "weekend", "recorded 00:00:00", "no Date"]


def buckets(frame, offsets):
    """offsets: (EDT, EST) offsets in hours, each a scalar or a per-row array."""
    et = frame["ts"] + pd.to_timedelta(np.where(frame["dst"], offsets[0], offsets[1]), unit="h")
    mins = et.dt.hour * 60 + et.dt.minute
    conds = [frame["ts"].isna().to_numpy(), ~frame["timed"].to_numpy(), (et.dt.day_of_week >= 5).to_numpy(),
             (mins < 540).to_numpy(), (mins < 570).to_numpy(), (mins < 960).to_numpy()]
    codes = np.select(conds, [6, 5, 4, 0, 1, 2], 3)
    return pd.Series(pd.Categorical.from_codes(codes, BUCKETS), index=frame.index)


timed_by_host = tk_host[tk["timed"]].value_counts()
print(f"\n== (f) ticker-rows by US Eastern bucket ==\ntimed ticker-rows by host: {timed_by_host.to_dict()}")
applied = {h: fits[h] for h in timed_by_host.index if h in fits}
fit_dst = tk_host.map({h: o[0] for h, o in applied.items()}).fillna(FACE_VALUE[0]).to_numpy()
fit_std = tk_host.map({h: o[1] for h, o in applied.items()}).fillna(FACE_VALUE[1]).to_numpy()
print("fits applied: " + "; ".join(f"{h}: ET = recorded {o[0]:+d}h (EDT) / {o[1]:+d}h (EST), {describe(*o)}"
                                   for h, o in applied.items()) + "; any other host: UTC as labeled")
print("weekend = Saturday/Sunday of the ET date; weekdays approximate trading days (holidays ignored)")
for name, offs in (("per-host fit", (fit_dst, fit_std)), ("UTC as labeled", FACE_VALUE)):
    b = buckets(tk, offs)
    timed_b = b[~b.isin(["recorded 00:00:00", "no Date"])]
    print(f"\nunder {name}:")
    print(pd.DataFrame({
        "rows": b.value_counts().reindex(BUCKETS).fillna(0).astype(int),
        "pct_all_ticker_rows": (100 * b.value_counts(normalize=True)).reindex(BUCKETS).round(1),
        "pct_timed_ticker_rows": (100 * timed_b.value_counts(normalize=True)).reindex(BUCKETS).round(1),
    }).to_string())
    if name == "per-host fit":
        print("by year, % of timed ticker-rows:")
        ct = pd.crosstab(tk.loc[timed_b.index, "year"], timed_b.rename("bucket"), normalize="index") * 100
        ct["timed_rows"] = timed_b.groupby(tk.loc[timed_b.index, "year"]).size()
        print(ct.reindex(columns=BUCKETS[:5] + ["timed_rows"]).round(1).to_string())

# ---- (g) overlap with the nasdaq file -------------------------------------------------------
print("\n== (g) nasdaq.com share of All_external rows ==")
nas_hosts = sorted(h for h in host_ids if re.search(NASDAQ_HOST_RE, h))
print(f"hosts counted as nasdaq.com: {nas_hosts}")
yh = pd.Series(yr_host)
nas_share = {y: pct(sum(v for h, v in yh.loc[y].items() if h in nas_hosts), yr_rows[y]) for y in years}
tick_nas = tk_host.isin(nas_hosts)
print(pd.DataFrame({"rows": pd.Series(yr_rows), "pct_rows_nasdaq_host": pd.Series(nas_share),
                    "pct_ticker_rows_nasdaq_host": (tick_nas.groupby(tk["year"]).mean() * 100).round(1)})
      .reindex(OVERLAP_YEARS).to_string())

lo_day, hi_day = pd.Timestamp(OVERLAP_YEARS[0], 1, 1) - pd.Timedelta(days=1), pd.Timestamp(OVERLAP_YEARS[-1] + 1, 1, 2)
nas_parts, nas_year_host = [], Counter()
for chunk in pd.read_csv(nasdaq_path, usecols=["Date", "Article_title", "Stock_symbol", "Url"], dtype=str,
                         chunksize=1_000_000):
    day = pd.to_datetime(chunk["Date"].str[:10], format="%Y-%m-%d", errors="coerce")
    sym = chunk["Stock_symbol"].str.strip().str.upper()
    keep = (sym.notna() & (sym != "") & (day >= lo_day) & (day < hi_day)).to_numpy()
    if keep.any():
        t = chunk["Article_title"][keep].fillna("")
        t_norm = t.str.casefold().str.replace(r"\s+", " ", regex=True).str.strip()
        n_host = chunk["Url"][keep].str.strip().str.lower().str.extract(HOST_RE, expand=False).fillna("<no host>")
        nas_year_host.update(pd.DataFrame({"y": day[keep].dt.year, "h": n_host}).value_counts().to_dict())
        nas_parts.append(pd.DataFrame({
            "k": hash_cols(s=sym[keep], t=t),
            "kn": hash_cols(s=sym[keep], t=t_norm),
            "d": day[keep].to_numpy().astype("datetime64[D]").astype(np.int32),
            "year": day[keep].dt.year.to_numpy(),
            "ts_n": pd.to_datetime(chunk["Date"][keep], format="%Y-%m-%d %H:%M:%S UTC", errors="coerce")
                      .astype("datetime64[s]").to_numpy(),
        }))
nas = pd.concat(nas_parts, ignore_index=True)
print(f"nasdaq file ticker-rows dated {lo_day.date()}..{(hi_day - pd.Timedelta(days=1)).date()}: {len(nas):,}")
print("nasdaq file ticker-rows by URL host (% of the year's ticker-rows, top 6):")
nyh = pd.Series(nas_year_host)
for y in OVERLAP_YEARS:
    s = nyh.loc[y].sort_values(ascending=False)
    print(f"{y} (n={s.sum():,}): " + ", ".join(f"{k} {pct(v, s.sum())}" for k, v in s.head(6).items()))
exact_set = nas[["k", "d"]].drop_duplicates()
near_set = pd.concat([nas[["k", "d"]].assign(d=nas["d"] + s) for s in (-1, 0, 1)]).drop_duplicates()
norm_set = nas[["kn", "d"]].drop_duplicates()
k_any = nas["k"].unique()

ext = pd.concat(ov_parts, ignore_index=True)
rows = []
for y in OVERLAP_YEARS:
    trip = ext[ext["year"] == y].drop_duplicates(["k", "d"])
    if trip.empty:
        continue
    exact = trip.merge(exact_set, on=["k", "d"], how="left", indicator=True)["_merge"].eq("both").to_numpy()
    near = trip.merge(near_set, on=["k", "d"], how="left", indicator=True)["_merge"].eq("both").to_numpy()
    norm = trip.merge(norm_set, on=["kn", "d"], how="left", indicator=True)["_merge"].eq("both").to_numpy()
    nas_y = exact_set[nas.loc[exact_set.index, "year"].to_numpy() == y]
    back = nas_y.merge(trip[["k", "d"]], on=["k", "d"], how="left", indicator=True)["_merge"].eq("both")
    timed_trip = trip[trip["timed"]]
    clock = timed_trip[["k", "d", "ts"]].merge(nas[["k", "d", "ts_n"]], on=["k", "d"])
    clock = clock.assign(same=clock["ts"] == clock["ts_n"], nas_midnight=clock["ts_n"] == clock["ts_n"].dt.normalize())
    clock = clock.groupby(["k", "d"]).agg(same=("same", "any"), nas_midnight=("nas_midnight", "all"))
    rows.append({
        "year": y, "ext_triples": len(trip),
        "pct_exact": pct(exact.sum(), len(trip)),
        "pct_within_1day": pct(near.sum(), len(trip)),
        "pct_ticker_title_any_date": pct(trip["k"].isin(k_any).sum(), len(trip)),
        "pct_exact_normalized_title": pct(norm.sum(), len(trip)),
        "nasdaq_triples": len(nas_y),
        "pct_nasdaq_triples_in_ext": pct(back.sum(), len(nas_y)),
        "ext_timed_triples": len(timed_trip),
        "pct_timed_same_Date_in_nasdaq": pct(clock["same"].sum(), len(clock)),
        "pct_timed_nasdaq_00:00:00": pct(clock["nas_midnight"].sum(), len(clock)),
    })
print("\n(ticker, date, title) triples of All_external ticker-rows also present in nasdaq_exteral_data.csv")
print("(date = recorded date as-is; normalized = casefold + collapsed whitespace; any_date window "
      f"{lo_day.date()}..{(hi_day - pd.Timedelta(days=1)).date()}; the last two columns compare the full Date "
      "value of timed All_external triples with their exact nasdaq-file matches):")
print(pd.DataFrame(rows).set_index("year").to_string())
