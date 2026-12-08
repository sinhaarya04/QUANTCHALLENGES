# Quant Challenges

A collection of self-contained quantitative trading challenges. Each folder is a full
research-to-backtest pipeline on one asset or universe. Most size a daily exposure between
-1.0 (100% short) and +1.5 (150% long) and are scored on Calmar ratio.

## What's inside

### `QQQ/` - Exposure model backtest
A robust, interpretable exposure model for QQQ that combines:
- **Long-term signals** (`LT_Score`) to define market regimes
- **Short-term signals** (`ST_Score`) to position within regime ranges
- **Volatility gates** (VIX) to de-risk in stressed conditions
- **Risk limits + smoothing** for production safety

Run it: `python QQQ/backtest_exposure_model.py` - results land in `backtest_results.csv` / `.png`.

### `QQQOPTIONS/` - Volatility-regime adaptive options flow strategy
An equity-options strategy on QQQ engineered toward a **Calmar ratio >= 1.5** target. Three-stage pipeline:

1. `preprocess_options.py` - clean raw options chains
2. `build_daily_features.py` - construct daily options-flow features
3. `train_and_backtest.py` - model training + backtest

- [`STRATEGY_WRITEUP.md`](QQQOPTIONS/STRATEGY_WRITEUP.md) - strategy summary: features, ensemble model, risk layers, results
- [`STRATEGY_DESIGN_CALMAR_1.5.md`](QQQOPTIONS/STRATEGY_DESIGN_CALMAR_1.5.md) - full design doc with risk framework, tuning guide and deployment notes

The raw options EOD files (several GB) are not in the repo.

### `MEMESTOCKS/` - Meme stock breakout backtester
Notebook-based backtester (`backtester.ipynb`) for a 3-filter breakout entry with dynamic
ATR-based trailing exits across high-volatility names (RKLB, MSTR, HUT, SPCE, ...).
See [`STRATEGY_WRITEUP.md`](MEMESTOCKS/STRATEGY_WRITEUP.md) for the entry filters, exit logic and results.

### `GOLD/` - GLD exposure backtester
`backtester.ipynb` is the same variable-exposure framework applied to GLD: `DataLoader` and
`IndicatorCalculator` feed pluggable `Signal` subclasses, while the `Strategy` and
`PerformanceEvaluator` classes are fixed to prevent look-ahead bias. It expects a daily
OHLCV export named `GLD_Daily.csv` next to the notebook (not committed).

## Getting started

```bash
git clone https://github.com/sinhaarya04/QUANTCHALLENGES.git
cd QUANTCHALLENGES
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

Each challenge folder is independent; `cd` in and run. CSV inputs are git-ignored except the
small QQQ base file, so download price data before running the notebooks.

## Tech stack

pandas, numpy, scikit-learn, matplotlib, seaborn, Jupyter

---

Research projects, not investment advice.
