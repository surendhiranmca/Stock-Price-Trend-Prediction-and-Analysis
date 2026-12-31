"""Interactive Streamlit Dashboard for Stock Price Trend Prediction & Analysis using LSTM.

Run with:
    streamlit run app/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# Ensure project root is importable when launched via `streamlit run app/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (  # noqa: E402
    COMPANIES,
    GRAPHS_DIR,
    LOOKBACK_WINDOW,
    METRICS_PATH,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    SUMMARY_CSV_PATH,
    ticker_slug,
)
from src.data_loader import download_stock_data  # noqa: E402
from src.indicators import add_technical_indicators, build_company_summary  # noqa: E402
from src.model_utils import predict_next_day  # noqa: E402

st.set_page_config(
    page_title="Stock Price Trend Prediction & Analysis (LSTM)",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle modern dark dashboard polish
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .metric-card {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 0.75rem;
    }
    .metric-label { color: #94A3B8; font-size: 0.80rem; text-transform: uppercase; letter-spacing: 0.04em; }
    .metric-value { color: #F8FAFC; font-size: 1.55rem; font-weight: 700; margin-top: 2px; }
    .metric-sub { font-size: 0.85rem; margin-top: 2px; }
    .disclaimer-box {
        background: rgba(245, 158, 11, 0.10);
        border-left: 4px solid #F59E0B;
        border-radius: 6px;
        padding: 10px 14px;
        color: #FDE68A;
        font-size: 0.85rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_metrics() -> dict[str, dict]:
    if not METRICS_PATH.exists():
        return {}
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_stock_df(ticker: str, refresh_live: bool = False) -> pd.DataFrame:
    processed_path = PROCESSED_DATA_DIR / f"{ticker_slug(ticker)}_processed.csv"
    if not refresh_live and processed_path.exists():
        return pd.read_csv(processed_path, index_col="Date", parse_dates=True)
    raw_df = download_stock_data(ticker, force_refresh=refresh_live)
    return add_technical_indicators(raw_df)


@st.cache_data(show_spinner=False)
def load_predictions_df(ticker: str) -> pd.DataFrame | None:
    pred_path = PROCESSED_DATA_DIR / f"{ticker_slug(ticker)}_predictions.csv"
    if pred_path.exists():
        return pd.read_csv(pred_path, parse_dates=["Date"])
    return None


@st.cache_resource(show_spinner=False)
def load_saved_model_and_scaler(ticker: str):
    slug = ticker_slug(ticker)
    model_path = MODELS_DIR / f"{slug}_lstm.keras"
    scaler_path = MODELS_DIR / f"{slug}_scaler.joblib"
    if not model_path.exists() or not scaler_path.exists():
        return None, None
    from tensorflow.keras.models import load_model

    return load_model(model_path), joblib.load(scaler_path)


def format_inr(value: float) -> str:
    return f"₹{value:,.2f}"


# ---------------- Sidebar ----------------
with st.sidebar:
    st.title("📈 LSTM Stock Analyzer")
    st.caption("5-Year Historical Trend Analysis & Next-Day Close Forecasting")

    ticker_options = list(COMPANIES.keys())
    selected_ticker = st.selectbox(
        "Select Company",
        options=ticker_options,
        format_func=lambda t: f"{COMPANIES[t]['name']} ({t})",
        index=0,
    )

    time_range = st.radio(
        "Chart Time Window",
        options=["6M", "1Y", "2Y", "5Y"],
        index=3,
        horizontal=True,
    )

    st.markdown("---")
    st.subheader("Technical Overlays")
    show_candlestick = st.checkbox("Candlestick Chart", value=False)
    show_sma20 = st.checkbox("SMA 20", value=True)
    show_sma50 = st.checkbox("SMA 50", value=True)
    show_sma200 = st.checkbox("SMA 200", value=True)
    show_ema20 = st.checkbox("EMA 20", value=False)
    show_bb = st.checkbox("Bollinger Bands (20, 2)", value=False)

    st.markdown("---")
    refresh_live = st.button("🔄 Fetch Latest Data (yfinance)", use_container_width=True)
    st.caption("Default view loads cached 5-year CSV data for instant speed.")

    st.markdown("---")
    st.markdown(
        "**Project Info**\n"
        "- Model: 2-layer LSTM (Keras)\n"
        "- Lookback: 60 trading days\n"
        "- Split: 80% Train / 20% Test (time-based)\n"
        "- Baseline: Yesterday's closing price\n"
        "- Disclaimer: *Educational only*"
    )

# ---------------- Load Data ----------------
metrics_all = load_metrics()
company_info = COMPANIES[selected_ticker]

if refresh_live:
    st.cache_data.clear()

try:
    df_full = load_stock_df(selected_ticker, refresh_live=refresh_live)
except Exception as exc:
    st.error(f"Could not load data for {selected_ticker}: {exc}")
    st.info("Run `python -m src.train` first or check your internet connection.")
    st.stop()

range_days_map = {"6M": 182, "1Y": 365, "2Y": 730, "5Y": 3650}
cutoff_date = df_full.index[-1] - pd.Timedelta(days=range_days_map[time_range])
df_view = df_full.loc[df_full.index >= cutoff_date].copy()

ticker_metrics = metrics_all.get(selected_ticker)
preds_df = load_predictions_df(selected_ticker)

# ---------------- Header ----------------
st.title(f"{company_info['full_name']} ({selected_ticker})")
st.caption(
    f"Sector: **{company_info['sector']}** | Data Range: **{df_full.index[0].date()}** to **{df_full.index[-1].date()}** "
    f"({len(df_full):,} trading days)"
)

st.markdown(
    '<div class="disclaimer-box"><strong>Learning Project Disclaimer:</strong> '
    "This dashboard uses historical Yahoo Finance data and an LSTM model for educational demonstration only. "
    "Stock markets are inherently noisy and unpredictable. Do <strong>not</strong> use these predictions as financial or investment advice.</div>",
    unsafe_allow_html=True,
)

# ---------------- Top KPI Row ----------------
latest_close = float(df_full["Close"].iloc[-1])
prev_close = float(df_full["Close"].iloc[-2])
day_chg = latest_close - prev_close
day_chg_pct = (day_chg / prev_close) * 100.0
latest_rsi = float(df_full["RSI_14"].dropna().iloc[-1])
latest_vol = float(df_full["Volatility_21d"].dropna().iloc[-1])

# Live next-day prediction from saved model when live data refreshed, else cached
next_pred = None
if ticker_metrics:
    if refresh_live:
        model, scaler = load_saved_model_and_scaler(selected_ticker)
        if model is not None and scaler is not None:
            next_pred = predict_next_day(model, scaler, df_full["Close"], lookback=LOOKBACK_WINDOW)
    else:
        next_pred = float(ticker_metrics["next_day_predicted_close"])

k1, k2, k3, k4, k5 = st.columns(5)

with k1:
    chg_color = "#10B981" if day_chg >= 0 else "#EF4444"
    arrow = "▲" if day_chg >= 0 else "▼"
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Latest Close</div>'
        f'<div class="metric-value">{format_inr(latest_close)}</div>'
        f'<div class="metric-sub" style="color:{chg_color}">{arrow} {day_chg:+.2f} ({day_chg_pct:+.2f}%)</div></div>',
        unsafe_allow_html=True,
    )

with k2:
    if next_pred is not None:
        pred_delta = next_pred - latest_close
        pred_pct = (pred_delta / latest_close) * 100.0
        p_color = "#10B981" if pred_delta >= 0 else "#EF4444"
        p_arrow = "▲" if pred_delta >= 0 else "▼"
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Next-Day LSTM Forecast</div>'
            f'<div class="metric-value">{format_inr(next_pred)}</div>'
            f'<div class="metric-sub" style="color:{p_color}">{p_arrow} {pred_delta:+.2f} ({pred_pct:+.2f}%)</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="metric-card"><div class="metric-label">Next-Day LSTM Forecast</div>'
            '<div class="metric-value">N/A</div>'
            '<div class="metric-sub" style="color:#94A3B8">Train model first</div></div>',
            unsafe_allow_html=True,
        )

with k3:
    rsi_tag = "Overbought (>70)" if latest_rsi >= 70 else ("Oversold (<30)" if latest_rsi <= 30 else "Neutral Zone")
    rsi_color = "#EF4444" if latest_rsi >= 70 else ("#10B981" if latest_rsi <= 30 else "#60A5FA")
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">RSI (14-Day)</div>'
        f'<div class="metric-value">{latest_rsi:.1f}</div>'
        f'<div class="metric-sub" style="color:{rsi_color}">{rsi_tag}</div></div>',
        unsafe_allow_html=True,
    )

with k4:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">21D Ann. Volatility</div>'
        f'<div class="metric-value">{latest_vol:.1f}%</div>'
        f'<div class="metric-sub" style="color:#94A3B8">Annualized risk</div></div>',
        unsafe_allow_html=True,
    )

with k5:
    if ticker_metrics:
        lm = ticker_metrics["lstm_metrics"]
        bm = ticker_metrics["baseline_metrics"]
        delta_rmse = lm["RMSE"] - bm["RMSE"]
        verdict = "Beats baseline" if delta_rmse < 0 else f"+{delta_rmse:.2f} vs baseline"
        v_color = "#10B981" if delta_rmse < 0 else "#F59E0B"
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">LSTM Test RMSE</div>'
            f'<div class="metric-value">₹{lm["RMSE"]:.2f}</div>'
            f'<div class="metric-sub" style="color:{v_color}">{verdict}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="metric-card"><div class="metric-label">LSTM Test RMSE</div>'
            '<div class="metric-value">N/A</div>'
            '<div class="metric-sub" style="color:#94A3B8">No metrics found</div></div>',
            unsafe_allow_html=True,
        )

# ---------------- Main Tabs ----------------
tab_overview, tab_indicators, tab_forecast, tab_compare, tab_data = st.tabs(
    [
        "📊 Price & Volume",
        "🧭 Moving Averages, RSI & Volatility",
        "🤖 LSTM Prediction & Error Scores",
        "⚖️ Company Comparison",
        "🗂️ Raw Data & Summary",
    ]
)

# ---- Tab 1: Price & Volume ----
with tab_overview:
    fig_pv = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.74, 0.26],
        subplot_titles=(f"{company_info['name']} Price Chart ({time_range})", "Trading Volume"),
    )

    if show_candlestick:
        fig_pv.add_trace(
            go.Candlestick(
                x=df_view.index,
                open=df_view["Open"],
                high=df_view["High"],
                low=df_view["Low"],
                close=df_view["Close"],
                name="OHLC",
                increasing_line_color="#10B981",
                decreasing_line_color="#EF4444",
            ),
            row=1,
            col=1,
        )
    else:
        fig_pv.add_trace(
            go.Scatter(
                x=df_view.index,
                y=df_view["Close"],
                name="Close Price",
                line=dict(color="#60A5FA", width=2.0),
                fill="tozeroy",
                fillcolor="rgba(96, 165, 250, 0.08)",
            ),
            row=1,
            col=1,
        )

    if show_sma20:
        fig_pv.add_trace(
            go.Scatter(x=df_view.index, y=df_view["SMA_20"], name="SMA 20", line=dict(color="#FBBF24", width=1.3)),
            row=1,
            col=1,
        )
    if show_sma50:
        fig_pv.add_trace(
            go.Scatter(x=df_view.index, y=df_view["SMA_50"], name="SMA 50", line=dict(color="#F97316", width=1.3)),
            row=1,
            col=1,
        )
    if show_sma200:
        fig_pv.add_trace(
            go.Scatter(x=df_view.index, y=df_view["SMA_200"], name="SMA 200", line=dict(color="#EF4444", width=1.4)),
            row=1,
            col=1,
        )
    if show_ema20:
        fig_pv.add_trace(
            go.Scatter(
                x=df_view.index,
                y=df_view["EMA_20"],
                name="EMA 20",
                line=dict(color="#A78BFA", width=1.3, dash="dot"),
            ),
            row=1,
            col=1,
        )
    if show_bb:
        fig_pv.add_trace(
            go.Scatter(
                x=df_view.index,
                y=df_view["BB_Upper"],
                name="BB Upper",
                line=dict(color="#64748B", width=1.0, dash="dash"),
            ),
            row=1,
            col=1,
        )
        fig_pv.add_trace(
            go.Scatter(
                x=df_view.index,
                y=df_view["BB_Lower"],
                name="BB Lower",
                line=dict(color="#64748B", width=1.0, dash="dash"),
                fill="tonexty",
                fillcolor="rgba(148, 163, 184, 0.08)",
            ),
            row=1,
            col=1,
        )

    vol_colors = np.where(df_view["Close"] >= df_view["Open"], "rgba(16,185,129,0.55)", "rgba(239,68,68,0.55)")
    fig_pv.add_trace(
        go.Bar(x=df_view.index, y=df_view["Volume"], name="Volume", marker_color=vol_colors),
        row=2,
        col=1,
    )

    fig_pv.update_layout(
        height=600,
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=55, b=30),
        hovermode="x unified",
    )
    fig_pv.update_yaxes(title_text="Price (INR)", row=1, col=1)
    fig_pv.update_yaxes(title_text="Volume", row=2, col=1)
    st.plotly_chart(fig_pv, use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{time_range} High", format_inr(float(df_view["High"].max())))
    c2.metric(f"{time_range} Low", format_inr(float(df_view["Low"].min())))
    period_ret = ((df_view["Close"].iloc[-1] / df_view["Close"].iloc[0]) - 1.0) * 100.0
    c3.metric(f"{time_range} Return", f"{period_ret:+.2f}%")
    c4.metric("Avg Daily Volume", f"{int(df_view['Volume'].mean()):,}")

# ---- Tab 2: Technical Indicators ----
with tab_indicators:
    col_rsi, col_vol = st.columns(2)

    with col_rsi:
        fig_rsi = go.Figure()
        fig_rsi.add_trace(
            go.Scatter(x=df_view.index, y=df_view["RSI_14"], name="RSI (14)", line=dict(color="#A78BFA", width=1.8))
        )
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="#EF4444", annotation_text="Overbought (70)")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="#10B981", annotation_text="Oversold (30)")
        fig_rsi.update_layout(
            title=f"{company_info['name']} — Relative Strength Index (RSI 14)",
            yaxis=dict(range=[0, 100], title="RSI"),
            height=360,
            template="plotly_dark",
            margin=dict(l=40, r=20, t=50, b=30),
        )
        st.plotly_chart(fig_rsi, use_container_width=True)

    with col_vol:
        fig_vol = go.Figure()
        fig_vol.add_trace(
            go.Scatter(
                x=df_view.index,
                y=df_view["Volatility_21d"],
                name="21D Ann. Volatility (%)",
                line=dict(color="#F59E0B", width=1.8),
                fill="tozeroy",
                fillcolor="rgba(245, 158, 11, 0.12)",
            )
        )
        fig_vol.update_layout(
            title=f"{company_info['name']} — Rolling 21-Day Annualized Volatility",
            yaxis_title="Volatility (%)",
            height=360,
            template="plotly_dark",
            margin=dict(l=40, r=20, t=50, b=30),
        )
        st.plotly_chart(fig_vol, use_container_width=True)

    col_macd, col_dist = st.columns(2)

    with col_macd:
        fig_macd = go.Figure()
        hist_colors = np.where(df_view["MACD_Hist"] >= 0, "rgba(16,185,129,0.65)", "rgba(239,68,68,0.65)")
        fig_macd.add_trace(go.Bar(x=df_view.index, y=df_view["MACD_Hist"], name="Histogram", marker_color=hist_colors))
        fig_macd.add_trace(go.Scatter(x=df_view.index, y=df_view["MACD"], name="MACD", line=dict(color="#60A5FA", width=1.6)))
        fig_macd.add_trace(
            go.Scatter(x=df_view.index, y=df_view["MACD_Signal"], name="Signal", line=dict(color="#F97316", width=1.4))
        )
        fig_macd.update_layout(
            title=f"{company_info['name']} — MACD (12, 26, 9)",
            yaxis_title="MACD",
            height=350,
            template="plotly_dark",
            margin=dict(l=40, r=20, t=50, b=30),
        )
        st.plotly_chart(fig_macd, use_container_width=True)

    with col_dist:
        fig_ret = go.Figure()
        fig_ret.add_trace(
            go.Histogram(
                x=df_view["Daily_Return"].dropna() * 100.0,
                nbinsx=45,
                name="Daily Returns (%)",
                marker_color="#3B82F6",
                opacity=0.82,
            )
        )
        fig_ret.add_vline(x=0, line_dash="dash", line_color="#F8FAFC")
        fig_ret.update_layout(
            title=f"{company_info['name']} — Daily Return Distribution (%)",
            xaxis_title="Daily Return (%)",
            yaxis_title="Trading Days",
            height=350,
            template="plotly_dark",
            margin=dict(l=40, r=20, t=50, b=30),
        )
        st.plotly_chart(fig_ret, use_container_width=True)

# ---- Tab 3: LSTM Prediction & Error Scores ----
with tab_forecast:
    if not ticker_metrics or preds_df is None:
        st.warning("Trained model outputs not found yet. Run `python -m src.train` to train the LSTM models.")
    else:
        lm = ticker_metrics["lstm_metrics"]
        bm = ticker_metrics["baseline_metrics"]

        st.subheader(f"Actual vs Predicted Closing Price — {company_info['name']} Test Set")
        st.caption(
            f"Strict chronological split: Train **{ticker_metrics['train_records']}** days | "
            f"Test **{ticker_metrics['test_records']}** days (**{ticker_metrics['test_start']}** to **{ticker_metrics['test_end']}**) | "
            f"Scaler fitted on **training data only** | Lookback: **{ticker_metrics['lookback_window']}** days"
        )

        # Side-by-side comparison table
        comp_df = pd.DataFrame(
            [
                {
                    "Model": "LSTM (2-layer Keras)",
                    "RMSE (₹)": lm["RMSE"],
                    "MAE (₹)": lm["MAE"],
                    "MAPE (%)": lm["MAPE_Pct"],
                    "R²": lm["R2"],
                    "Dir. Accuracy (%)": lm.get("Directional_Accuracy_Pct", "—"),
                },
                {
                    "Model": "Baseline (Yesterday's Price)",
                    "RMSE (₹)": bm["RMSE"],
                    "MAE (₹)": bm["MAE"],
                    "MAPE (%)": bm["MAPE_Pct"],
                    "R²": bm["R2"],
                    "Dir. Accuracy (%)": "—",
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        # Interactive Actual vs Predicted Plotly Chart
        fig_pred = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.72, 0.28],
            subplot_titles=("Actual vs LSTM vs Yesterday's-Price Baseline", "Prediction Error (Predicted − Actual)"),
        )
        fig_pred.add_trace(
            go.Scatter(x=preds_df["Date"], y=preds_df["Actual_Close"], name="Actual Close", line=dict(color="#F8FAFC", width=2.2)),
            row=1,
            col=1,
        )
        fig_pred.add_trace(
            go.Scatter(x=preds_df["Date"], y=preds_df["LSTM_Predicted"], name="LSTM Predicted", line=dict(color="#3B82F6", width=1.9)),
            row=1,
            col=1,
        )
        fig_pred.add_trace(
            go.Scatter(
                x=preds_df["Date"],
                y=preds_df["Baseline_Yesterday"],
                name="Yesterday Baseline",
                line=dict(color="#F59E0B", width=1.4, dash="dash"),
            ),
            row=1,
            col=1,
        )
        fig_pred.add_trace(
            go.Scatter(x=preds_df["Date"], y=preds_df["LSTM_Error"], name="LSTM Error", line=dict(color="#3B82F6", width=1.3)),
            row=2,
            col=1,
        )
        fig_pred.add_trace(
            go.Scatter(
                x=preds_df["Date"],
                y=preds_df["Baseline_Error"],
                name="Baseline Error",
                line=dict(color="#F59E0B", width=1.1, dash="dash"),
            ),
            row=2,
            col=1,
        )
        fig_pred.add_hline(y=0, line_color="#94A3B8", line_width=0.9, row=2, col=1)
        fig_pred.update_layout(
            height=580,
            template="plotly_dark",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0),
            margin=dict(l=40, r=20, t=55, b=30),
        )
        fig_pred.update_yaxes(title_text="Price (INR)", row=1, col=1)
        fig_pred.update_yaxes(title_text="Error (INR)", row=2, col=1)
        st.plotly_chart(fig_pred, use_container_width=True)

        # Training loss + Honest takeaway
        c_loss, c_note = st.columns([1.3, 1.0])
        with c_loss:
            hist = ticker_metrics.get("history", {})
            if hist.get("loss"):
                epochs = list(range(1, len(hist["loss"]) + 1))
                fig_loss = go.Figure()
                fig_loss.add_trace(go.Scatter(x=epochs, y=hist["loss"], name="Train Loss (Huber)", line=dict(color="#3B82F6", width=2)))
                if hist.get("val_loss"):
                    fig_loss.add_trace(
                        go.Scatter(x=epochs, y=hist["val_loss"], name="Val Loss (Huber)", line=dict(color="#EF4444", width=2))
                    )
                fig_loss.update_layout(
                    title=f"Training vs Validation Loss ({ticker_metrics['epochs_run']} Epochs)",
                    xaxis_title="Epoch",
                    yaxis_title="Huber Loss (Scaled Returns)",
                    height=330,
                    template="plotly_dark",
                    margin=dict(l=40, r=20, t=45, b=30),
                )
                st.plotly_chart(fig_loss, use_container_width=True)

        with c_note:
            st.markdown("#### 🔍 Interpretation Note")
            diff_rmse = lm["RMSE"] - bm["RMSE"]
            if diff_rmse < 0:
                st.success(
                    f"For **{company_info['name']}**, the LSTM beat the naive yesterday's-price baseline "
                    f"by **₹{abs(diff_rmse):.2f}** RMSE ({lm['MAPE_Pct']:.2f}% MAPE)."
                )
            else:
                st.info(
                    f"For **{company_info['name']}**, the naive yesterday's-price baseline is slightly lower "
                    f"by **₹{abs(diff_rmse):.2f}** RMSE. This is a well-known phenomenon in daily stock forecasting: "
                    "prices behave closely like a random walk, so univariate lag-only LSTMs closely track yesterday's close."
                )
            st.markdown(
                f"- **Modeling Target:** Daily log-returns (stationarity avoids out-of-range scaling drift)\n"
                f"- **Latest Actual Close ({ticker_metrics['data_end']}):** {format_inr(latest_close)}\n"
                f"- **Next-Day LSTM Estimate:** {format_inr(next_pred if next_pred is not None else ticker_metrics['next_day_predicted_close'])}\n"
                f"- **Model File:** `{ticker_metrics['model_file']}`\n"
                f"- **Scaler File:** `{ticker_metrics['scaler_file']}`"
            )

# ---- Tab 4: Company Comparison ----
with tab_compare:
    st.subheader("Cross-Company Performance, Risk & LSTM Error Comparison")

    all_dfs = {}
    for t in ticker_options:
        try:
            all_dfs[t] = load_stock_df(t, refresh_live=False)
        except Exception:
            pass

    if len(all_dfs) >= 2:
        fig_norm = go.Figure()
        colors = ["#3B82F6", "#10B981", "#F59E0B", "#EF4444", "#A78BFA"]
        for i, (t, d) in enumerate(all_dfs.items()):
            d_sub = d.loc[d.index >= cutoff_date]
            if not d_sub.empty:
                norm = (d_sub["Close"] / d_sub["Close"].iloc[0]) * 100.0
                fig_norm.add_trace(
                    go.Scatter(x=d_sub.index, y=norm, name=f"{COMPANIES[t]['name']}", line=dict(color=colors[i % len(colors)], width=1.9))
                )
        fig_norm.add_hline(y=100, line_dash="dash", line_color="#94A3B8")
        fig_norm.update_layout(
            title=f"Normalized Price Performance (Base = 100, {time_range})",
            yaxis_title="Index (Start = 100)",
            height=420,
            template="plotly_dark",
            hovermode="x unified",
            margin=dict(l=40, r=20, t=50, b=30),
        )
        st.plotly_chart(fig_norm, use_container_width=True)

        # Summary Table
        if SUMMARY_CSV_PATH.exists():
            summary_df = pd.read_csv(SUMMARY_CSV_PATH)
        else:
            summary_df = build_company_summary(all_dfs, COMPANIES)

        st.markdown("#### 5-Year Company Risk & Return Summary")
        display_cols = [
            "Company",
            "Sector",
            "Latest_Close",
            "Total_Return_Pct",
            "CAGR_Pct",
            "Annual_Volatility_Pct",
            "Max_Drawdown_Pct",
            "Latest_RSI_14",
        ]
        st.dataframe(summary_df[[c for c in display_cols if c in summary_df.columns]], use_container_width=True, hide_index=True)

        # All-company LSTM vs Baseline bar chart
        if metrics_all:
            comp_rows = [
                {
                    "Company": m["company"],
                    "LSTM_RMSE": m["lstm_metrics"]["RMSE"],
                    "Baseline_RMSE": m["baseline_metrics"]["RMSE"],
                    "LSTM_MAE": m["lstm_metrics"]["MAE"],
                    "Baseline_MAE": m["baseline_metrics"]["MAE"],
                    "LSTM_MAPE": m["lstm_metrics"]["MAPE_Pct"],
                    "Baseline_MAPE": m["baseline_metrics"]["MAPE_Pct"],
                }
                for m in metrics_all.values()
            ]
            mdf = pd.DataFrame(comp_rows)

            c_b1, c_b2 = st.columns(2)
            with c_b1:
                fig_rmse = go.Figure()
                fig_rmse.add_trace(go.Bar(x=mdf["Company"], y=mdf["LSTM_RMSE"], name="LSTM RMSE", marker_color="#3B82F6"))
                fig_rmse.add_trace(go.Bar(x=mdf["Company"], y=mdf["Baseline_RMSE"], name="Baseline RMSE", marker_color="#F59E0B"))
                fig_rmse.update_layout(
                    barmode="group",
                    title="RMSE: LSTM vs Yesterday Baseline (₹)",
                    height=350,
                    template="plotly_dark",
                    margin=dict(l=40, r=20, t=45, b=30),
                )
                st.plotly_chart(fig_rmse, use_container_width=True)

            with c_b2:
                fig_mape = go.Figure()
                fig_mape.add_trace(go.Bar(x=mdf["Company"], y=mdf["LSTM_MAPE"], name="LSTM MAPE (%)", marker_color="#10B981"))
                fig_mape.add_trace(go.Bar(x=mdf["Company"], y=mdf["Baseline_MAPE"], name="Baseline MAPE (%)", marker_color="#F59E0B"))
                fig_mape.update_layout(
                    barmode="group",
                    title="MAPE: LSTM vs Yesterday Baseline (%)",
                    height=350,
                    template="plotly_dark",
                    margin=dict(l=40, r=20, t=45, b=30),
                )
                st.plotly_chart(fig_mape, use_container_width=True)

        # Correlation heatmap
        corr_path = GRAPHS_DIR / "return_correlation_heatmap.png"
        if corr_path.exists():
            st.markdown("#### Daily Return Correlation Matrix")
            st.image(str(corr_path), width=520)

# ---- Tab 5: Raw Data & Download ----
with tab_data:
    st.subheader(f"Recent Processed Dataset — {company_info['name']} ({selected_ticker})")
    st.dataframe(df_full.tail(60).sort_index(ascending=False), use_container_width=True)
    csv_bytes = df_full.to_csv().encode("utf-8")
    st.download_button(
        label=f"⬇️ Download {selected_ticker} Full CSV",
        data=csv_bytes,
        file_name=f"{ticker_slug(selected_ticker)}_5y_indicators.csv",
        mime="text/csv",
    )
    if preds_df is not None:
        st.download_button(
            label=f"⬇️ Download {selected_ticker} Test Predictions CSV",
            data=preds_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{ticker_slug(selected_ticker)}_lstm_predictions.csv",
            mime="text/csv",
        )
