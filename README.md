# BTCUSDT · From spot signals to perpetual execution

[中文摘要](README.zh-CN.md) · [Methods and data dictionary](METHODS.md) · [Forecast table](results/forecast.csv) · [Execution table](results/execution.csv) · [Paired intervals](results/paired.csv)

**Does Binance spot order flow improve 500 ms BTCUSDT perpetual forecasts after accounting for information arrival and execution costs?**

Two frozen LightGBM regressors share 75 perpetual predictors. M2 adds eight spot and cross-market predictors. Only the perpetual is traded. The evaluation covers **1–30 September 2025 UTC**.

![Forecast tails, post-fill price movement and net round trips](figures/forecast-to-execution.svg)

*Figure 1.* Panel A ranks forecasts by absolute score within each day. Panels B and C use historical entry thresholds, independent positions and simulated book sweeps. Recorded arrival uses the archive clock with a 10 ms floor.

## Main results

Both order legs have 100 ms latency. Orders target 10,000 USDT per entry. The assumed fee is **0.5 bp per side** for sensitivity analysis. Returns are in basis points unless indicated.

| Metric | 10 ms · M1 | 10 ms · M2 | Recorded · M1 | Recorded · M2 |
|:--|--:|--:|--:|--:|
| Mean daily Pearson IC | 0.28773 | 0.29223 | 0.23560 | 0.23616 |
| Top 0.01% signed return | 0.491 | 1.089 | 0.259 | 0.504 |
| Round trips | 181 | 537 | 139 | 454 |
| 500 ms post-fill markout | −0.011 | 0.991 | 0.205 | 0.490 |
| Mean gross round trip | 0.093 | 1.554 | −0.075 | 0.831 |
| Mean net round trip | −0.907 | 0.554 | −1.075 | −0.169 |
| Break-even fee per side | 0.046 | 0.777 | −0.038 | 0.416 |
| Monthly net P&L (USDT) | −163.30 | **295.52** | −148.67 | **−76.29** |

- **Signal selection.** With a fixed 10 ms feed, M2 improved the daily top 0.01% signed return on 30 of 30 days. With recorded arrivals it improved on 25 days. The daily rankings are retrospective diagnostics.
- **Execution.** M2 beat M1 in daily net P&L on 24 days with a 10 ms feed and 13 days with recorded arrivals. A paired three-day block bootstrap gives 95% intervals of [6.38, 25.64] and [−2.25, 8.35] USDT for the respective mean daily differences.
- **Fees.** Across [40 latency settings](results/sensitivity.csv), M2 produced positive monthly P&L in 26 settings at 0.5 bp per side, two at 1 bp and zero at 2 bp. The settings share one market history.

## Reproduce the tables and figure

Use Python 3.13 in a clean environment. Run from the repository root. This path uses the included derived observations and needs no exchange credentials or market downloads.

```bash
python -m pip install -r requirements.txt
python src/report.py
python src/plot.py
python -m unittest discover -s tests -v
```

The report recomputes 30 daily pairs from 480 forecast summaries, reconciles costs on 1,311 simulated round trips and summarizes the archived fee grid. [Raw replay and model fitting instructions](METHODS.md) describe the additional inputs required for each stage.

## Scope

This is a retrospective, single-month study. The fixed 10 ms scenario is faster than recorded delivery. September 1 and 15 were examined during data validation. Clock differences, sampling and past model selection limit causal interpretation. The recorded-clock results provide insufficient evidence of persistent net profitability. The execution model omits own impact, funding and live order acknowledgements.

Data sources: [CryptoHFTData](https://www.cryptohftdata.com/exchanges/binance) and [Binance public trades](https://data.binance.vision/). The repository distributes derived research outputs and frozen estimators. Source market archives remain with their providers.
