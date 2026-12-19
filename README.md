# Does an SVI smile land inside BTC option quotes?

**Question.** Fit one SVI smile per Deribit BTC expiry. Is the fitted price inside the bid-ask, is it free of butterfly and calendar arbitrage, and where does it fail?

**Data.** One snapshot from the public Deribit API (no key), 2026-12-19 10:42 UTC. 358 out-of-the-money quotes with a bid above zero and |ln(K/F)| <= 1, 8 of 12 expiries (4 to 279 days). I could not confirm Deribit's terms allow redistribution, so `download.py` fetches the data. A new download gives different numbers.

**Method.** Black-76 in units of the forward, rate 0 (matches Deribit's mark to 3.5e-6 BTC). Every 4th strike per expiry is held out, never the highest: 85 held out, 273 for training. SVI is fitted by least squares on (model - mid) / half-spread. Baselines: a 3-parameter quadratic in total variance with the same loss, and one flat volatility (median of the mid-implied variances). Butterfly: Gatheral's g(k) >= 0. Calendar: total variance rises with expiry at the same k. Grid k in [-1, 1].

**Known at decision time.** Only the snapshot quotes. I saw held-out numbers on earlier snapshots. The edge rule and baselines came after the first results (the first rule gave 85 of 87 inside).

**Result.** Held-out quotes inside the bid-ask: SVI 83 of 85 (97.6%), quadratic 62.4%, flat volatility 5.9%. Training strikes: SVI 93.0%. Deribit's own mark: 98.8% (not independent, quotes are posted around it).

| expiry | days | held out | SVI inside | quadratic inside |
|---|---|---|---|---|
| 2026-12-23 | 4 | 3 | 3 | 3 |
| 2026-12-25 | 6 | 8 | 7 | 2 |
| 2027-01-01 | 13 | 5 | 5 | 5 |
| 2027-01-29 | 41 | 18 | 17 | 8 |
| 2027-02-26 | 69 | 12 | 12 | 11 |
| 2027-03-26 | 97 | 13 | 13 | 9 |
| 2027-06-25 | 188 | 13 | 13 | 7 |
| 2027-09-24 | 279 | 13 | 13 | 8 |

Both misses (6 days, k = -0.21; 41 days, k = 0.77) are above the ask. No butterfly violation on the grid. No calendar violation inside the quoted strikes; outside them 3 of 7 adjacent pairs cross, up to 137 of 401 grid points, where the fit is extrapolating.

![smiles](results/smiles.png)
![misses](results/misses.png)

**What could be wrong.** One snapshot, 85 correlated held-out quotes, interpolation only. Wide spreads make "inside" easy. Two fits sit on a parameter bound.

**Run.** `python -m venv .venv && .venv/bin/pip install -r requirements.txt && PATH=.venv/bin:$PATH ./run_all.sh`. Tests: `.venv/bin/pytest`.
