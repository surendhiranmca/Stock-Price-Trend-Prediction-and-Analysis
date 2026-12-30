"""Programmatically builds the complete Jupyter Notebook deliverable."""

from __future__ import annotations

import nbformat as nbf

from src.config import NOTEBOOKS_DIR, ensure_directories


def build_notebook() -> str:
    ensure_directories()
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str):
        cells.append(nbf.v4.new_markdown_cell(text.strip() + "\n"))

    def code(text: str):
        cells.append(nbf.v4.new_code_cell(text.strip() + "\n"))

    md(
        """
# Stock Price Trend Prediction and Analysis using LSTM

**Project Goal:** Analyze 5 years of historical NSE stock price data (TCS, Infosys, Reliance, HDFC Bank, and Wipro), explore trends using Moving Averages, RSI, MACD, and Volatility, and forecast the next trading day's closing price using a stacked LSTM deep learning model in TensorFlow/Keras — benchmarked strictly against a naive **"yesterday's price"** baseline.

> **Disclaimer:** This is an educational learning project, **not** financial or investment advice.

### Roadmap Covered
1. Data collection & cleaning (`yfinance`, 5-year daily OHLCV)
2. Exploratory Data Analysis (Moving Averages, RSI-14, Rolling Volatility, Company Comparison, Return Correlation)
3. Time-based split, **train-only** `StandardScaler` on stationary daily log-returns, 60-day sliding windows, and naive "yesterday's price" baseline
4. Stacked LSTM training, evaluation (RMSE, MAE, MAPE, R²), Actual vs Predicted plots, and next-day forecast
"""
    )

    code(
        """
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    COMPANIES,
    LOOKBACK_WINDOW,
    TRAIN_SPLIT_RATIO,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    METRICS_PATH,
    SUMMARY_CSV_PATH,
    GRAPHS_DIR,
    ticker_slug,
)
from src.data_loader import load_all_stocks
from src.indicators import add_technical_indicators, build_company_summary
from src.model_utils import prepare_time_series_data, evaluate_predictions, predict_next_day

plt.rcParams["figure.figsize"] = (12, 4.8)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

print("Project root:", PROJECT_ROOT)
print("Tracked companies:", list(COMPANIES.keys()))
"""
    )

    md("## 1. Load & Clean 5-Year Historical Stock Data")
    code(
        """
tickers = list(COMPANIES.keys())
raw_datasets = load_all_stocks(tickers, force_refresh=False)

for t, d in raw_datasets.items():
    nulls = int(d.isna().sum().sum())
    print(f"{t:12s} | Rows: {len(d):4d} | {d.index[0].date()} -> {d.index[-1].date()} | Nulls: {nulls}")

raw_datasets["TCS.NS"].tail()
"""
    )

    md("## 2. Technical Indicators & Exploratory Data Analysis")
    code(
        """
enriched_datasets = {t: add_technical_indicators(d) for t, d in raw_datasets.items()}
summary_df = build_company_summary(enriched_datasets, COMPANIES)
summary_df[[
    "Company", "Sector", "Latest_Close", "Total_Return_Pct",
    "CAGR_Pct", "Annual_Volatility_Pct", "Max_Drawdown_Pct", "Latest_RSI_14"
]]
"""
    )

    code(
        """
# Normalized 5-Year Price Comparison (Base = 100)
fig, ax = plt.subplots(figsize=(12, 4.8))
for ticker, df in enriched_datasets.items():
    ax.plot(df.index, df["Normalized_Close"], label=f"{COMPANIES[ticker]['name']} ({ticker})", linewidth=1.6)
ax.axhline(100, color="gray", linestyle="--", linewidth=0.9)
ax.set_title("5-Year Normalized Closing Price Comparison (Base = 100)")
ax.set_ylabel("Index (Start = 100)")
ax.legend(ncol=3)
plt.tight_layout()
plt.show()
"""
    )

    code(
        """
# Featured Stock Deep-Dive: TCS Price, Moving Averages, RSI(14), Volume
tcs = enriched_datasets["TCS.NS"]
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0, 0.9]})

axes[0].plot(tcs.index, tcs["Close"], label="Close", color="#1E293B", linewidth=1.3)
axes[0].plot(tcs.index, tcs["SMA_20"], label="SMA 20", color="#2563EB", linewidth=1.1)
axes[0].plot(tcs.index, tcs["SMA_50"], label="SMA 50", color="#F59E0B", linewidth=1.1)
axes[0].plot(tcs.index, tcs["SMA_200"], label="SMA 200", color="#EF4444", linewidth=1.1)
axes[0].set_title("TCS (TCS.NS) — Close Price & Moving Averages")
axes[0].set_ylabel("INR")
axes[0].legend(ncol=4)

axes[1].plot(tcs.index, tcs["RSI_14"], color="#7C3AED", linewidth=1.1)
axes[1].axhline(70, color="#EF4444", linestyle="--", linewidth=0.9)
axes[1].axhline(30, color="#10B981", linestyle="--", linewidth=0.9)
axes[1].set_ylim(0, 100)
axes[1].set_ylabel("RSI (14)")

axes[2].bar(tcs.index, tcs["Volume"] / 1e6, color="#64748B", alpha=0.65, width=1.5)
axes[2].set_ylabel("Volume (M)")
axes[2].set_xlabel("Date")

plt.tight_layout()
plt.show()
"""
    )

    code(
        """
# Rolling 21-Day Annualized Volatility & Return Correlation Matrix
fig, ax = plt.subplots(figsize=(12, 4.3))
for ticker, df in enriched_datasets.items():
    ax.plot(df.index, df["Volatility_21d"], label=COMPANIES[ticker]["name"], linewidth=1.2)
ax.set_title("Rolling 21-Day Annualized Volatility (%)")
ax.set_ylabel("Volatility (%)")
ax.legend(ncol=5)
plt.tight_layout()
plt.show()

returns_df = pd.DataFrame({COMPANIES[t]["name"]: d["Daily_Return"] for t, d in enriched_datasets.items()}).dropna()
print("Daily Return Correlation Matrix:")
returns_df.corr().round(3)
"""
    )

    md(
        """
## 3. Time-Based Split, Scaling (Train Only), Sequences & Baseline

Key anti-leakage & stationarity practices:
- **No random shuffling:** first 80% of trading days = training set, final 20% = test set.
- **Stationary daily log-returns:** modeling `r[t] = ln(Close[t] / Close[t-1])` avoids `MinMaxScaler` out-of-range saturation when prices move below the training min (e.g., TCS in 2026) or above the training max.
- **`StandardScaler` fit ONLY on training log-returns**, then applied to the test window.
- **Baseline:** naive "yesterday's closing price" persistence forecast (`r[t] = 0`) aligned to the exact same test dates.
"""
    )

    code(
        """
sample_split = prepare_time_series_data(enriched_datasets["TCS.NS"], lookback=LOOKBACK_WINDOW, train_ratio=TRAIN_SPLIT_RATIO)
print("X_train shape:", sample_split.X_train.shape)
print("y_train shape:", sample_split.y_train.shape)
print("X_test shape :", sample_split.X_test.shape)
print("y_test shape :", sample_split.y_test_actual.shape)
print(f"Train period : {sample_split.train_dates[0].date()} -> {sample_split.train_dates[-1].date()}")
print(f"Test period  : {sample_split.test_dates[0].date()} -> {sample_split.test_dates[-1].date()}")

baseline_scores = evaluate_predictions(sample_split.y_test_actual, sample_split.baseline_pred)
print("TCS Yesterday's-Price Baseline:", baseline_scores)
"""
    )

    md(
        """
## 4. Trained LSTM Evaluation vs Baseline (All 5 Companies)

Below we load the trained Keras LSTM models (`models/*.keras`), fitted scalers (`models/*_scaler.joblib`), and saved test evaluation metrics (`models/model_metrics.json`) produced by `python -m src.train`.
"""
    )

    code(
        """
with METRICS_PATH.open("r", encoding="utf-8") as f:
    metrics_all = json.load(f)

rows = []
for ticker, m in metrics_all.items():
    lm = m["lstm_metrics"]
    bm = m["baseline_metrics"]
    rows.append({
        "Company": m["company"],
        "Ticker": ticker,
        "Latest Close (INR)": m["latest_close"],
        "Next-Day LSTM (INR)": m["next_day_predicted_close"],
        "LSTM RMSE": lm["RMSE"],
        "Baseline RMSE": bm["RMSE"],
        "LSTM MAE": lm["MAE"],
        "Baseline MAE": bm["MAE"],
        "LSTM MAPE (%)": lm["MAPE_Pct"],
        "Baseline MAPE (%)": bm["MAPE_Pct"],
        "LSTM R2": lm["R2"],
        "Beats Baseline (RMSE)": m["lstm_beats_baseline_rmse"],
    })

results_df = pd.DataFrame(rows)
results_df
"""
    )

    code(
        """
# Actual vs LSTM Predicted vs Baseline for TCS, Infosys & Reliance
for ticker in ["TCS.NS", "INFY.NS", "RELIANCE.NS"]:
    slug = ticker_slug(ticker)
    preds_df = pd.read_csv(PROCESSED_DATA_DIR / f"{slug}_predictions.csv", parse_dates=["Date"])
    m = metrics_all[ticker]
    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.plot(preds_df["Date"], preds_df["Actual_Close"], label="Actual Close", color="#0F172A", linewidth=1.7)
    ax.plot(
        preds_df["Date"],
        preds_df["LSTM_Predicted"],
        label=f"LSTM (RMSE: {m['lstm_metrics']['RMSE']:.2f})",
        color="#2563EB",
        linewidth=1.5,
    )
    ax.plot(
        preds_df["Date"],
        preds_df["Baseline_Yesterday"],
        label=f"Yesterday Baseline (RMSE: {m['baseline_metrics']['RMSE']:.2f})",
        color="#F59E0B",
        linewidth=1.1,
        linestyle="--",
    )
    ax.set_title(f"{m['company']} ({ticker}) — Actual vs LSTM Predicted vs Yesterday Baseline")
    ax.set_ylabel("Close Price (INR)")
    ax.legend()
    plt.tight_layout()
    plt.show()
"""
    )

    code(
        """
# Grouped bar chart: RMSE and MAE comparison across all companies
names = results_df["Company"].tolist()
x = np.arange(len(names))
w = 0.36

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
ax1.bar(x - w / 2, results_df["LSTM RMSE"], w, label="LSTM", color="#2563EB")
ax1.bar(x + w / 2, results_df["Baseline RMSE"], w, label="Yesterday Baseline", color="#F59E0B")
ax1.set_xticks(x)
ax1.set_xticklabels(names, rotation=15)
ax1.set_title("RMSE Comparison (Lower is Better)")
ax1.set_ylabel("INR")
ax1.legend()

ax2.bar(x - w / 2, results_df["LSTM MAE"], w, label="LSTM", color="#10B981")
ax2.bar(x + w / 2, results_df["Baseline MAE"], w, label="Yesterday Baseline", color="#F59E0B")
ax2.set_xticks(x)
ax2.set_xticklabels(names, rotation=15)
ax2.set_title("MAE Comparison (Lower is Better)")
ax2.set_ylabel("INR")
ax2.legend()

plt.tight_layout()
plt.show()
"""
    )

    md(
        """
## 5. Key Takeaways & Conclusion

1. **Leak-free evaluation & stationarity matter:** Fitting `StandardScaler` strictly on chronological training log-returns ensures realistic out-of-sample error metrics even when stocks enter new price regimes (e.g., TCS falling below its training minimum in 2026).
2. **Baseline benchmark insight:** On daily closing prices, the simple "yesterday's price" baseline is remarkably competitive due to near-random-walk behavior in liquid large-cap stocks. An honest comparison prevents overclaiming deep learning performance.
3. **Technical indicators complement forecasting:** Moving Averages (20/50/200), RSI (14), and 21-day annualized volatility give useful context on trend regime, momentum extremes, and risk.
4. **Next steps:** Adding multivariate inputs (volume, RSI, macro indices, news sentiment), predicting log returns instead of raw price levels, and using walk-forward validation are strong improvements for future work.

*Disclaimer: This notebook is strictly for learning and portfolio demonstration — not investment advice.*
"""
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }

    out_path = NOTEBOOKS_DIR / "stock_price_lstm_analysis.ipynb"
    nbf.write(nb, out_path)
    return str(out_path)


if __name__ == "__main__":
    print("Wrote notebook to:", build_notebook())
