"""Loughran–McDonald dictionary baseline (ADR-007): the end-2013 word lists and a tone per headline.

load_lists     reads the pinned Master Dictionary and keeps the Positive and Negative words listed at the end of a year.
headline_tone  counts list words in each headline: P, N and tone = (P - N) / (P + N), or 0 without a list word.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.scoring import sha256_file

LM_FILE = "Loughran-McDonald_MasterDictionary_1993-2025.csv"
LM_SHA256 = "e2d1328682bab7d2187684fb9f5420bb730401c9eefc00daf835edd203f4859d"
AS_OF = 2013
WORD = r"[A-Z]+"  # a word is a run of letters after upper-casing, as the dictionary's own entries are


def listed(flag: pd.Series, as_of: int = AS_OF) -> pd.Series:
    """Flag years -> on the list at the end of as_of: added in 1..as_of, or removed after as_of (a year below -as_of).
    A removed word keeps only its removal year, so it is taken to have been listed before then (ADR-007)."""
    return ((flag > 0) & (flag <= as_of)) | (flag < -as_of)


def load_lists(path: Path, as_of: int = AS_OF, sha256: str | None = LM_SHA256) -> tuple[frozenset[str], frozenset[str]]:
    """Master Dictionary CSV -> (positive, negative) words listed at the end of as_of. Raises unless the file's
    sha256 matches the pin (pass sha256=None only in tests). Words such as NA or NULL stay words, not missing values."""
    if sha256 is not None and sha256_file(path) != sha256:
        raise ValueError(f"{path}: sha256 differs from the pinned {sha256[:12]}… (ADR-007)")
    d = pd.read_csv(path, usecols=["Word", "Positive", "Negative"], keep_default_na=False, na_values=[])
    pos = frozenset(d.loc[listed(d["Positive"], as_of), "Word"])
    neg = frozenset(d.loc[listed(d["Negative"], as_of), "Word"])
    if pos & neg:
        raise ValueError(f"words on both lists: {sorted(pos & neg)[:5]}")
    return pos, neg


def headline_tone(headline: pd.Series, pos: frozenset[str], neg: frozenset[str]) -> pd.DataFrame:
    """Headlines -> P, N (list words counted with repeats) and tone = (P - N) / (P + N), 0 when P + N == 0.
    No negation handling and no edits to the lists (ADR-007)."""
    words = headline.str.upper().str.findall(WORD)
    p = words.map(lambda ws: sum(w in pos for w in ws)).astype("int16")
    n = words.map(lambda ws: sum(w in neg for w in ws)).astype("int16")
    total = (p + n).to_numpy()
    tone = np.divide((p - n).to_numpy(), total, out=np.zeros(len(total)), where=total > 0)
    return pd.DataFrame({"P": p, "N": n, "tone": tone}, index=headline.index)
