<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Focus-Backtesting-red?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Assets-QQQ%20%7C%20Options%20%7C%20Meme%20Stocks-purple?style=for-the-badge" />
</p>

<h1 align="center">🏆 Quant Challenges</h1>

<p align="center">
  <b>A collection of self-contained quantitative trading challenges — each one a full research-to-backtest pipeline</b>
</p>

---

## 📦 What's inside

### 📊 `QQQ/` — Exposure Model Backtest
A robust, interpretable exposure model for QQQ that combines:
- **Long-term signals** (`LT_Score`) to define market regimes
- **Short-term signals** (`ST_Score`) to position within regime ranges
- **Volatility gates** (VIX) to de-risk in stressed conditions
- **Risk limits + smoothing** for production safety

Run it: `python QQQ/backtest_exposure_model.py` — results land in `backtest_results.csv` / `.png`.

### 🎯 `QQQOPTIONS/` — Volatility-Regime Adaptive Options Flow Strategy
An equity-options strategy on QQQ engineered toward a **Calmar ratio ≥ 1.5** target. Three-stage pipeline:

1. `preprocess_options.py` — clean raw options chains
2. `build_daily_features.py` — construct daily options-flow features
3. `train_and_backtest.py` — model training + backtest

Full design doc with risk framework, tuning guide, and deployment notes in [`STRATEGY_DESIGN_CALMAR_1.5.md`](QQQOPTIONS/STRATEGY_DESIGN_CALMAR_1.5.md).

### 🚀 `MEMESTOCKS/` — Meme Stock Backtester
Notebook-based backtester (`backtester.ipynb`) exploring strategies on high-retail-attention names.

## 🚀 Getting started

```bash
git clone https://github.com/sinhaarya04/QUANTCHALLENGES.git
cd QUANTCHALLENGES
pip install pandas numpy matplotlib seaborn scikit-learn
```

Each challenge folder is independent — cd in and run.

## 🧰 Tech stack

`pandas` · `numpy` · `scikit-learn` · `matplotlib` · `seaborn`

---

<p align="center"><i>Research projects — not investment advice.</i></p>
