# Stock Price Trend Prediction and Analysis using LSTM

An end-to-end machine learning & deep learning project that analyzes **5 years of historical NSE stock prices** (`TCS`, `Infosys`, `Reliance`, `HDFC Bank`, and `Wipro`) from Yahoo Finance, studies trends using **Moving Averages, RSI, MACD, Bollinger Bands, and Volatility**, predicts the **next trading day's closing price** with a stacked **LSTM model (TensorFlow/Keras)**, and benchmarks it strictly against a naive **"yesterday's price"** baseline inside an interactive **Streamlit dashboard**.

> **Disclaimer:** This is an educational learning project, **not** financial or investment advice. Stock prices are volatile and inherently noisy; past patterns do not guarantee future results.

---

## Key Features

- **5-Year Historical Data (`yfinance`)**: Automated download, MultiIndex flattening, cleaning, deduplication, and CSV caching for 5 major NSE stocks (`TCS.NS`, `INFY.NS`, `RELIANCE.NS`, `HDFCBANK.NS`, `WIPRO.NS`).
- **Technical Indicators & EDA**: SMA 20 / 50 / 200, EMA 20, RSI (14), MACD (12, 26, 9), Bollinger Bands (20, 2), 21-day annualized rolling volatility, normalized performance comparison (Base = 100), and daily return correlation heatmap.
- **Leak-Free Time-Series Pipeline**:
  - Strict chronological **80% Train / 20% Test** split (zero shuffling).
  - **Stationary daily log-returns** (`r[t] = ln(Close[t] / Close[t-1])`) scaled using a **`StandardScaler` fitted on training data only** — avoiding the classic `MinMaxScaler` extrapolation failure when prices fall below the training minimum or rise above the training maximum.
  - 60-trading-day sliding window sequences and a **naive "yesterday's price" baseline** (`r[t] = 0`) evaluated on the exact same test dates.
- **Stacked LSTM Model (Keras)**: `Input(60, 1) → LSTM(64) → Dropout(0.25) → LSTM(32) → Dropout(0.25) → Dense(16, ReLU) → Dense(1)` trained with Huber loss, Adam optimizer, `EarlyStopping`, and `ReduceLROnPlateau`.
- **Interactive Streamlit Dashboard**: Company selector, time range filters (`6M`, `1Y`, `2Y`, `5Y`), candlestick/line toggle, technical overlays, actual vs predicted Plotly charts, next-day estimate, error metrics (RMSE, MAE, MAPE, R²), cross-company comparison, live `yfinance` refresh, and CSV downloads.

---

## Results Summary (Out-of-Sample Test Set: `2025-12-24` to `2026-12-29`)

| Company | Ticker | Latest Close (₹) | Next-Day LSTM (₹) | LSTM RMSE | Baseline RMSE | LSTM MAE | Baseline MAE | LSTM MAPE | R² | Beats Baseline (RMSE) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| TCS | `TCS.NS` | 2,470.70 | 2,471.75 (+0.04%) | 48.80 | 48.74 | 35.53 | 35.43 | 1.46% | 0.973 | No |
| Infosys | `INFY.NS` | 1,088.50 | 1,088.16 (-0.03%) | **24.47** | 24.47 | **18.07** | 18.09 | 1.55% | 0.978 | **Yes** |
| Reliance | `RELIANCE.NS` | 1,221.00 | 1,221.42 (+0.03%) | 20.32 | 20.30 | 14.42 | 14.39 | 1.08% | 0.941 | No |
| HDFC Bank | `HDFCBANK.NS` | 850.75 | 850.86 (+0.01%) | 11.96 | 11.91 | 8.99 | 8.90 | 1.14% | 0.976 | No |
| Wipro | `WIPRO.NS` | 183.18 | 183.19 (+0.00%) | **3.52** | 3.52 | **2.54** | 2.55 | 1.30% | 0.977 | **Yes** |

> **Key ML Insight:** In 2026, TCS fell below its training-set minimum (`₹2,610.6 → ₹1,961.4`). An initial raw-price `MinMaxScaler` LSTM saturated around `₹2,800` (~`₹480` RMSE / `18.47%` MAPE). Switching to **stationary daily log-returns** with a train-only `StandardScaler` eliminated regime-shift bias and lowered TCS RMSE to **`₹48.80` (`1.46%` MAPE)**, matching the strong naive random-walk benchmark — and slightly outperforming it on **Infosys** and **Wipro**.

---

## Visual Outputs

### 5-Year Normalized Price Comparison (Base = 100)
![Normalized Price Comparison](outputs/graphs/company_normalized_comparison.png)

### LSTM vs "Yesterday's Price" Naive Baseline
![Model vs Baseline Comparison](outputs/graphs/model_vs_baseline_comparison.png)

### TCS — Actual vs LSTM Predicted vs Baseline
![TCS Actual vs Predicted](outputs/graphs/tcs_ns_actual_vs_predicted.png)

### Daily Return Correlation Matrix
![Return Correlation Heatmap](outputs/graphs/return_correlation_heatmap.png)

---

## Project Structure

```text
├── app/
│   └── app.py                               # Interactive Streamlit dashboard
├── data/
│   ├── raw/                                 # Cached 5-year yfinance OHLCV CSVs
│   └── processed/                           # Cleaned CSVs with technical indicators & test predictions
├── models/
│   ├── *_lstm.keras                         # Saved Keras LSTM model weights (5 companies)
│   ├── *_scaler.joblib                      # Fitted train-only StandardScalers
│   └── model_metrics.json                   # Exact RMSE, MAE, MAPE, R², loss history & forecasts
├── notebooks/
│   └── stock_price_lstm_analysis.ipynb      # Executed Jupyter notebook (EDA + baseline + LSTM)
├── outputs/
│   └── graphs/                              # High-resolution Matplotlib PNG charts
├── reports/
│   └── Stock_Price_Trend_LSTM_Report.pdf    # 2-page project report PDF
├── src/
│   ├── config.py                            # Tickers, paths & hyperparameters
│   ├── data_loader.py                       # yfinance download & cleaning
│   ├── indicators.py                        # SMA, EMA, RSI, MACD, Bollinger, volatility
│   ├── model_utils.py                       # Chronological split, log-returns, LSTM, metrics
│   ├── visualize.py                         # Matplotlib graph generator
│   └── train.py                             # End-to-end training pipeline
├── .streamlit/config.toml                   # Streamlit dark theme config
├── build_notebook.py                        # Reproducible notebook builder
├── generate_report.py                       # 2-page PDF report generator (ReportLab)
├── requirements.txt                         # Pinned dependencies (Python 3.11/3.12 safe)
└── README.md
```

---

## Tools & Technologies

- **Language & Environment:** Python 3.11 / 3.12, VS Code, Jupyter Notebook
- **Data:** `yfinance`, Pandas, NumPy
- **Visualization:** Matplotlib, Plotly
- **Deep Learning & ML:** TensorFlow/Keras (LSTM), Scikit-learn
- **App & Deployment:** Streamlit, Streamlit Community Cloud, Git & GitHub
- **Reporting:** ReportLab (2-page PDF report)

---

## How to Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/surendhiranmca/Stock-Price-Trend-Prediction-and-Analysis.git
cd Stock-Price-Trend-Prediction-and-Analysis

# 2. Create & activate a virtual environment (Python 3.11 or 3.12 recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies (use requirements-dev.txt to also train/generate charts, notebook & PDF report)
pip install -r requirements-dev.txt

# 4. (Optional) Re-download data, retrain all 5 LSTM models & regenerate graphs
python -m src.train

# 5. Launch the interactive Streamlit dashboard
streamlit run app/app.py
```

> **Note:** Trained model weights (`models/`), cached 5-year datasets (`data/`), charts (`outputs/graphs/`), executed notebook (`notebooks/`), and the 2-page PDF report (`reports/`) are already included, so Step 5 runs immediately!

---

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (already hosted at `surendhiranmca/Stock-Price-Trend-Prediction-and-Analysis`).
2. Visit [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app** → select this repository, branch `main`, and main file path: **`app/app.py`**.
4. Click **Deploy** — Streamlit Cloud will install `requirements.txt` and serve the dashboard live!

---

## Deliverables Checklist

- [x] 5-year cleaned dataset with technical indicators (`data/`)
- [x] Executed Jupyter notebook (`notebooks/stock_price_lstm_analysis.ipynb`)
- [x] Trained LSTM model weights & scalers (`models/`)
- [x] Publication-quality graphs (`outputs/graphs/`)
- [x] Interactive Streamlit dashboard (`app/app.py`)
- [x] 2-page PDF report (`reports/Stock_Price_Trend_LSTM_Report.pdf`)
- [x] GitHub repository & README
- [ ] Live Streamlit Community Cloud URL *(deploy from GitHub in 1 click using steps above)*
