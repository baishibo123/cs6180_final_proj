"""Write <fill>/price_tickers.txt, the tickers the IBKR price fill accepts (ADR-018 amendment), from <fill>/manifest.csv.

A ticker is accepted when IBKR returned daily bars, IBKR's long name matches our point-in-time company name, and
the contract's primary exchange is a US stock exchange. The last rule drops OTC (PINK) contracts: IBKR resolves a
symbol to the contract that holds it today, and for a firm that left its exchange that contract's history runs on
into OTC trading after the delisting, which is outside the universe of exchange-listed common stock (ADR-011).

Usage: .venv/bin/python -m scripts.ibkr_accept data/ibkr
"""
import sys
from pathlib import Path

import pandas as pd

US_EXCHANGES = {"NYSE", "NASDAQ", "AMEX", "ARCA", "BATS", "NYSEAMERICAN"}
HEADER = ("# IBKR-filled tickers: bars returned, IBKR name matches our point-in-time name, "
          "primary exchange a US stock exchange (ADR-018 amendment)")


def accepted(manifest: pd.DataFrame) -> pd.Series:
    """Boolean mask over the manifest rows."""
    return (manifest["status"].eq("ok") & manifest["name_match"].eq(True)
            & manifest["primary_exchange"].isin(US_EXCHANGES))


def main() -> None:
    fill = Path(sys.argv[1])
    m = pd.read_csv(fill / "manifest.csv")
    keep = accepted(m)
    (fill / "price_tickers.txt").write_text("\n".join([HEADER, *sorted(m.loc[keep, "ticker"])]) + "\n")
    ok = m[m["status"].eq("ok")]
    print(pd.crosstab(ok["primary_exchange"], ok["name_match"], margins=True).to_string())
    print("accepted:", int(keep.sum()), m.loc[keep, "primary_exchange"].value_counts().to_dict())


if __name__ == "__main__":
    main()
