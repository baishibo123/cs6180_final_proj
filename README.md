# cs6180_final_proj

A quasi-replication of Lopez-Lira & Tang (2023, arXiv:2304.07619). The paper asks whether
sentiment scores that a language model gives to news headlines predict next-day stock returns.

This project makes two changes to that setup:

- **Scoring model.** Headlines are scored with DatedGPT-instruct. Its annual vintages are each
  trained only on text up to a cutoff year. A headline from year y is scored by the vintage of
  year y−1 and compared with a later vintage.
- **News data.** News comes from FNSPID, 2014–2023.

## Documents

| File | Contents |
|---|---|
| `docs/decisions.md` | Design decisions (ADRs) |
| `docs/cleaning-standard.md` | How FNSPID news becomes the headline table |
| `docs/verified-facts.md` | Checked facts and measurements, with sources |
| `docs/critiques.md` | Critiques and rejected methods, collected for the report |
| `docs/colab.md` | Runbook design for the scoring runs on Colab |

The repository does not include:

- the data (FNSPID news and prices, Nasdaq Trader symbol directories);
- the model weights.
