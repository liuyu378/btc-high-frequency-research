# Replication protocol

[Main results](README.en.md) · [File inventory](data/manifest.csv) · [Quality](data/quality.csv) · [Excluded intervals](data/gaps.csv)

## 1. Reproducibility levels

1. **Statistical replication** runs from this checkout. The report uses per-day sufficient statistics and simulated fills. The 40-condition sensitivity table uses monthly aggregates from the original grid.
2. **Frozen-model replay** additionally requires the archived September inputs. The model files and calibration thresholds are in [models](models/). The replay generates the two principal feed scenarios at 100 ms order latency. It checks each date against the included derived data.
3. **Refitting** requires separately prepared 2024 feature panels. The fitting procedure is included. The training panels and the provider-specific 2024 ingestion pipeline are outside this release.

### Replay one day

Run commands from the repository root. Acquire the inputs under the providers' terms. Place files at the relative paths in [data/manifest.csv](data/manifest.csv), which gives original URLs, byte counts and SHA-256 hashes of the stored files. Availability and access requirements may change. The manifest includes both raw Parquet and compressed copies. The hashes refer to the exact stored representation.

For a given UTC day each market requires the previous hour of depth, all 24 hours of depth and trades, hour 00 of the next day for both streams, and the official daily BTCUSDT trades ZIP. Follow the manifest paths including pre/post files for boundary hours. For September 1 use August 31 hour 23 depth and September 2 hour 00 as boundaries.

```bash
python -m pip install -r requirements-replay.txt
python src/book.py 2025-09-01
python src/replay.py 2025-09-01
python src/measure.py 2025-09-01
```

All three commands accept multiple September dates. Intermediate tapes and day-level predictions go into `scratch/`. Use a fresh working directory when changing inputs or parameters because replay skips cached predictions. The shipped regression references assume unchanged parameters.

### Optional refit

`python src/train.py` reads `samples/train/YYYY-MM-01.npy` for each month of 2024. Each array is the valid 100 ms feature matrix, float32 with 83 columns in [features.py](src/features.py) order. For January–October supply matching `.npz` files with `r` (row indices sampled at most once per second) and `y` (targets aligned to those indices, first column in bp). Original sampling selected a random offset 0–9 per second with NumPy default_rng seeded by YYYYMMDD, then intersected with valid rows. Training used 836,670 rows, with zero weight on missing labels. The earlier spot feed used aggregated trades with simulated arrival. This input difference can shift the score distribution.

Each fit uses 50 boosting rounds, 15 leaves, learning rate 0.08 and seed 42. November and December supply 1,673,381 calibration scores per model. The higher sample quantile at 0.9999 of the absolute score gives thresholds 0.50301415 and 0.7869118 bp. Refits are written separately to `scratch/refit/`.

## 2. Book and clocks

`book.py` groups adjacent rows within each file by receipt time in microseconds and final update ID. A level update overwrites quantity, and zero deletes the level. Futures chain the predecessor ID to the prior final ID. The historical spot stream is screened for exact sequence adjacency. A discontinuity clears state. Depth accumulates from subsequent updates; the one-hour initial warm-up does not guarantee a complete far book.

The September archive produced 49,927,022 valid perpetual and 25,861,334 spot depth batches. The historical screen flagged 134 and 41 depth discontinuities respectively. Trade IDs, price, quantity, side and time are checked against Binance archives. Missing trades are not backfilled. Both markets enter the gap screen, including for M1. A post hoc mask excludes gaps and 30 minutes after each gap. This can preferentially exclude volatile markets.

At decision time t the model uses only messages with visibility time at or before t. For fixed delay d, visibility is event time plus d. For the recorded feed, take the cumulative maximum per stream of max(receipt time, event time + 10 ms). Feed code 0 denotes this recorded mode. Fill estimation instead uses exchange time. Millisecond times are converted to microseconds internally.

## 3. Forecasts and features

The target is 10,000 times the log ratio of the latest perpetual trade at t + 500 ms to the latest trade at t. Stale trade endpoints are excluded. Compute features every 100 ms. M1 and M2 share eligible timestamps within each clock scenario.

| Columns | Contents |
|---|---|
| 1–6 | Best-level imbalance, normalized depth imbalance, spread, trade–mid deviation, trade age and book age |
| 7–26 | Trade and mid returns, order flow imbalance, signed volume fraction and volume over 0.1, 0.5, 1 and 5 seconds |
| 27–33 | Order flow over 1, 10, 60 and 300 seconds and mean imbalance over the last three horizons |
| 34–75 | Six windows from 10 to 1,800 seconds for return, trend efficiency, realized volatility, volatility ratio, normalized return, autocorrelation and trade imbalance |
| 76–83 | Spot return, return differential, normalized basis, spot trade imbalance, imbalance differential, volume surprise, residual spot return and asymmetric lag correlation |

`data/daily_forecast.csv` stores per-day statistics. `top` is in percent. The top fractions select the same number of rows per model, possibly at different times. Ties use timestamp order. Signed return equals sign(score) times the observed target. Zero moves enter the mean but are excluded from directional accuracy. `dailyIC` weights daily Pearson correlations equally. `realized` weights signed returns by sample count. `early` and `late` split signed mid-price changes at 100 ms.

## 4. Execution and inference

`data/trades.csv` contains simulated round trips. `i` and `j` denote entry and exit decision indices relative to 1,810 seconds after midnight. A directional threshold crossing opens a position. The first opposite score, signal interruption or end of the evaluation grid closes it. There is no overlap within a model. Size rounds down to 0.001 BTC. Both legs sweep up to 150 levels at the latest published book before or at arrival. Reject insufficient depth and quotes aged 250 ms or more.

For side s (+1 long, −1 short), entry VWAP p and future mid m, markout is 10,000 × s × (m − p) / p, even if the strategy exited earlier. Net USDT equals s × (exit value − entry value) less the fee on both legs. Spread and sweep costs are embedded in VWAP. Break-even fee is 10,000 × total gross P&L / total two-sided turnover. Main tables average per-trade bp. The grid's bp columns use aggregate entry notional.

`src/report.py` computes M2 minus M1 within each UTC date, including zero-trade dates, then resamples ten circular blocks of three days 10,000 times with seed 202509. Percentile intervals describe a single month. They do not adjust for model searches. `results/paired.csv` uses top=0 for daily P&L, outside the forecast ranking scheme.
