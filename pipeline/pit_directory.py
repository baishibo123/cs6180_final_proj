"""Point-in-time security master built from Nasdaq Trader symbol directories (ADR-012).

Archived snapshots of nasdaqlisted.txt / otherlisted.txt say what each symbol meant on the
snapshot day. A news row (ticker, date) resolves to the entry nearest in time, within a
maximum gap, so renamed, delisted and recycled tickers get the identity they had on that date.
Security types follow docs/cleaning-standard.md §3.1; company names follow §3.2.
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd

FILE_RE = re.compile(r"(nasdaqlisted|otherlisted)_(\d{8})\d*\.txt")
KEEP_EXCHANGES = {"Q", "N", "A"}  # Nasdaq (every nasdaqlisted row), NYSE, NYSE American

# Rules 1-10 of cleaning-standard §3.1, tried in order; the first match wins.
# Patterns run on the lower-cased security name.
TYPE_RULES = [
    ("test", r"test stock|test security|nasdaq test"),
    ("warrant", r"\bwarrants?\b"),
    ("right", r"\brights?\b"),
    ("preferred", r"\bpreferred\b|\bpreference\b"),
    ("adr", r"american depositar|american depositor|\bads\b|\badr\b|\bgdrs?\b"),  # "Depositary" and "Depository"
    ("preferred", r"depositar|depositor"),
    ("note_or_bond", r"\bnotes?\b|\bdebentures?\b|\bbonds?\b"),
    ("fund", r"\betfs?\b|\betns?\b|index fund|\bfund\b|exchange.traded|business development"),
    ("mlp_units", r"common units|limited partner"),
    ("unit", r"\bunits?\b"),
    ("trust_shares", r"beneficial interest"),
    ("ordinary_shares", r"ordinary shares?|registered shares?|registry shares|subordinate voting"),
    ("common", r"comm?m?o?n\s+st(?:oc|co)k|commn stock|common shares?|\bclass [a-z]\b|capital stock"),
]
# A foreign legal form after the first word ("Total S.A.", "Equinor ASA"), or a country tag ("(Canada)").
# "(DE)" marks a Delaware issuer and overrides both ("Kosmos Energy Ltd. Common Shares (DE)").
_FOREIGN_FORM = (
    r"(?<=\s)(?:ltd|limited(?!\s+(?:liability|voting))|plc|p\.l\.c|s\.\s?a|sa|s\.\s?p\.\s?a|spa|n\.\s?v|nv|ag|se|asa"
    r"|a/s|ab|oyj|pjsc|ojsc|tbk|bhd|pty|b\.\s?v|gmbh|kgaa|s\.a\.b|sab|aktiengesellschaft)\.?(?![\w./])")
_COUNTRY_TAG = (
    r"\((?:canada|ireland|switzerland|netherlands|chile|bermuda|cayman islands|united kingdom|uk|israel|bahamas"
    r"|panama|liberia|marshall islands|jersey|guernsey|luxembourg|singapore|hong kong|china|mexico|brazil|greece)\)")
FOREIGN_NAME = rf"^(?!.*\((?:de|delaware)\)).*?(?:{_FOREIGN_FORM}|{_COUNTRY_TAG})"
# Rule 11 (ADR-017): no share description matched. A name that still describes a security or a fund is not a
# bare company name; a bare name is common stock unless it names a REIT, partnership or trust, or looks foreign.
BARE_NAME_RULES = [
    ("fund", r"\betns?\b|indexetn|\bindex\b|linked to|\bportfolio\b|powershares|proshares|\bipath\b|tracking stock"),
    ("other", r"%|\bdue\b|\bseries\b|\bsecurities\b|\bsecs?\b|\bcertificates?\b|\bcerts?\b|\bctfs?\b|\breceipts?\b"
              r"|\bshares?\b|\bpfd\b|\bnts?\b|\bbds\b|\bperp|\bzones\b|\binterests?\b|\bauthority\b"),
    ("reit_lp_trust", r"\breits?\b|\btrust\b|\bl\.\s?p\.|\blp\b|limited partnership"),
    ("foreign_name", FOREIGN_NAME),
]
_RULES = [(label, re.compile(pat)) for label, pat in TYPE_RULES + BARE_NAME_RULES]
# ADR-017 amendment: the REIT, partnership and foreign markers also apply to names typed common by rule 10.
# "Trust" stays bare-only, because in "Common Stock" names it also marks banks (Northern Trust).
_COMMON_EXCLUSIONS = [
    ("reit_lp_trust", re.compile(r"\breits?\b|real estate investment|\bl\.\s?p\.|\blp\b|limited partnership")),
    ("foreign_name", re.compile(FOREIGN_NAME)),
]
SHARE_DESC = re.compile(
    r"\s+(?:class [a-z]\s+)?(?:new\s+)?(?:comm?m?o?n\s+st(?:oc|co)k|commn stock|common shares?|capital stock)\b.*$",
    re.I)
LEGAL_SUFFIX = re.compile(
    r"(?:,?\s+(?:inc\.?|incorporated|corporation|corp\.?|company|co\.?|ltd\.?|limited|plc|n\.v\.|s\.a\.|l\.p\.|llc"
    r"|holdings?|group))+$", re.I)
# Tags that bare directory names carry after the company name.
TRAILING_TAGS = re.compile(
    r"(?:\s+(?:new|\(new\)|w/i|common(?:\s+st(?:k|ick))?|cmn\s+stk|com|\(de\)|\(holding company\)|\(reit\)))+\s*$",
    re.I)


def symbol_key(symbol: str) -> str:
    """One spelling for share classes: 'BRK.B', 'brk-b' -> 'BRK-B'."""
    return symbol.strip().upper().replace(".", "-")


def classify_security(name: str, is_etf: bool) -> str:
    """Security type of a directory entry (cleaning-standard §3.1)."""
    if is_etf:
        return "fund"
    low = name.lower()
    label = next((label for label, rx in _RULES if rx.search(low)), "common")  # no rule matched: a bare name
    if label == "common":
        label = next((lab for lab, rx in _COMMON_EXCLUSIONS if rx.search(low)), "common")
    return label


def _without_legal_suffix(name: str) -> str:
    return LEGAL_SUFFIX.sub("", name.strip(" ,.")).strip(" ,.")


def _dedouble(name: str) -> str:
    """'Rosetta Stone Rosetta Stone, Inc.' -> 'Rosetta Stone': some directory names repeat the company name."""
    words = name.split()
    for i in range(1, len(words)):
        left = " ".join(words[:i])
        if _without_legal_suffix(left).lower() == _without_legal_suffix(" ".join(words[i:])).lower():
            return left
    return name


def core_name(security_name: str) -> str:
    """'Merck & Co., Inc. Common Stock' -> 'Merck'; 'Apple Inc. - Common Stock' -> 'Apple'."""
    n = re.split(r"\s+-\s+", security_name)[0]
    n = SHARE_DESC.sub("", n)
    n = _dedouble(TRAILING_TAGS.sub("", n).strip())
    n = re.sub(r"\s*\(the\)\s*$", "", n.strip(), flags=re.I)
    n = re.sub(r"^the\s+", "", n, flags=re.I)  # "The Goldman Sachs Group, Inc." -> "Goldman Sachs Group, Inc."
    n = LEGAL_SUFFIX.sub("", n)
    n = re.sub(r"\s*(?:&|\band)\s*$", "", n, flags=re.I)
    return n.strip(" ,.")


def read_directory_file(path: Path) -> pd.DataFrame:
    """Rows (key, name, is_etf, exchange, snapshot) from one directory file; formats changed over time."""
    m = FILE_RE.fullmatch(path.name)
    if m is None:
        raise ValueError(f"not a directory snapshot file name: {path.name}")
    kind, day = m.group(1), m.group(2)
    snapshot = pd.Timestamp(date(int(day[:4]), int(day[4:6]), int(day[6:8])))
    df = pd.read_csv(path, sep="|", dtype=str, keep_default_na=False, on_bad_lines="skip")
    df = df[~df[df.columns[0]].str.startswith("File Creation")]
    is_etf = df["ETF"].eq("Y") if "ETF" in df.columns else pd.Series(False, index=df.index)
    if kind == "nasdaqlisted":
        symbol, exchange = df["Symbol"], pd.Series("Q", index=df.index)
    else:
        symbol, exchange = df["ACT Symbol"], df["Exchange"]
    out = pd.DataFrame({"key": symbol.map(symbol_key), "name": df["Security Name"].str.strip(),
                        "is_etf": is_etf.values, "exchange": exchange.values, "snapshot": snapshot})
    return out[out["key"].ne("") & out["name"].ne("")]


class PitDirectory:
    """All directory entries over time, resolvable by (ticker, date)."""

    def __init__(self, entries: pd.DataFrame):
        self.entries = entries.drop_duplicates(["key", "snapshot", "name"]).sort_values("snapshot").reset_index(drop=True)

    @classmethod
    def from_dirs(cls, *dirs: Path) -> "PitDirectory":
        files = sorted(p for d in dirs for p in Path(d).iterdir() if FILE_RE.fullmatch(p.name))
        if not files:
            raise FileNotFoundError(f"no directory snapshots in {dirs}")
        return cls(pd.concat([read_directory_file(p) for p in files], ignore_index=True))

    def first_word_counts(self) -> Counter:
        """How many distinct company names start with each (lower-cased) first word."""
        names = {core_name(n) for n in self.entries["name"].unique()}
        return Counter(n.split()[0].lower() for n in names if n)

    def resolve(self, rows: pd.DataFrame, max_gap_years: float = 3.0) -> pd.DataFrame:
        """Attach the nearest entry to each row of `rows` (columns `key`, `date` as Timestamp).

        Adds security_name, is_etf, exchange, snapshot and listing_gap_years; unmatched rows get NaN.
        """
        left = rows.reset_index().rename(columns={"index": "_row"})
        left["date"] = left["date"].astype("datetime64[ns]")
        left = left.sort_values("date")
        right = self.entries.rename(columns={"name": "security_name"})
        right["snapshot"] = right["snapshot"].astype("datetime64[ns]")
        right = right.sort_values("snapshot")
        merged = pd.merge_asof(left, right, left_on="date", right_on="snapshot", by="key",
                               direction="nearest", tolerance=pd.Timedelta(days=round(365.25 * max_gap_years)))
        merged["listing_gap_years"] = (merged["date"] - merged["snapshot"]).abs().dt.days / 365.25
        return merged.sort_values("_row").set_index("_row").rename_axis(None)
