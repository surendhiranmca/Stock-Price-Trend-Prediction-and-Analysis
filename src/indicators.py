"""Technical indicators and comparative financial metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's Relative Strength Index (RSI)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss is 0 and avg_gain > 0, RSI is 100; when both are 0, RSI is 50
    rsi = np.where((avg_loss == 0) & (avg_gain > 0), 100.0, rsi)
    rsi = np.where((avg_loss == 0) & (avg_gain == 0), 50.0, rsi)
    return pd.Series(rsi, index=close.index, name=f"RSI_{period}")


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Enrich an OHLCV DataFrame with moving averages, RSI, volatility, MACD, and Bollinger Bands."""
    out = df.copy()
    close = out["Close"]

    # Returns & normalized performance
    out["Daily_Return"] = close.pct_change()
    out["Log_Return"] = np.log(close / close.shift(1))
    out["Cumulative_Return"] = (close / close.iloc[0]) - 1.0
    out["Normalized_Close"] = (close / close.iloc[0]) * 100.0

    # Moving averages
    out["SMA_20"] = close.rolling(window=20).mean()
    out["SMA_50"] = close.rolling(window=50).mean()
    out["SMA_200"] = close.rolling(window=200).mean()
    out["EMA_20"] = close.ewm(span=20, adjust=False).mean()

    # Bollinger Bands (20-day, 2 std)
    rolling_std_20 = close.rolling(window=20).std()
    out["BB_Upper"] = out["SMA_20"] + 2.0 * rolling_std_20
    out["BB_Lower"] = out["SMA_20"] - 2.0 * rolling_std_20

    # Momentum: RSI (14)
    out["RSI_14"] = compute_rsi(close, period=14)

    # Trend / Momentum: MACD (12, 26, 9)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema_12 - ema_26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]

    # Volatility (21-day ~ 1 trading month, annualized in %)
    out["Volatility_21d"] = out["Daily_Return"].rolling(window=21).std() * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0

    # Intraday range %
    out["Daily_Range_Pct"] = ((out["High"] - out["Low"]) / out["Close"]) * 100.0

    return out


def build_company_summary(
    enriched_datasets: dict[str, pd.DataFrame],
    company_meta: dict[str, dict[str, str]],
) -> pd.DataFrame:
    """Summarize 5-year return, CAGR, annualized volatility, Sharpe-like ratio, and max drawdown."""
    rows: list[dict[str, object]] = []
    for ticker, df in enriched_datasets.items():
        close = df["Close"].dropna()
        returns = df["Daily_Return"].dropna()
        n_years = max((close.index[-1] - close.index[0]).days / 365.25, 1e-6)

        total_return_pct = ((close.iloc[-1] / close.iloc[0]) - 1.0) * 100.0
        cagr_pct = (((close.iloc[-1] / close.iloc[0]) ** (1.0 / n_years)) - 1.0) * 100.0
        ann_vol_pct = returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
        ann_return_pct = returns.mean() * TRADING_DAYS_PER_YEAR * 100.0
        sharpe_proxy = ann_return_pct / ann_vol_pct if ann_vol_pct > 0 else np.nan

        running_max = close.cummax()
        drawdown = (close / running_max) - 1.0
        max_drawdown_pct = drawdown.min() * 100.0

        latest_rsi = float(df["RSI_14"].dropna().iloc[-1])
        latest_vol_21d = float(df["Volatility_21d"].dropna().iloc[-1])

        rows.append(
            {
                "Ticker": ticker,
                "Company": company_meta[ticker]["name"],
                "Full_Name": company_meta[ticker]["full_name"],
                "Sector": company_meta[ticker]["sector"],
                "Records": len(df),
                "Start_Date": str(close.index[0].date()),
                "End_Date": str(close.index[-1].date()),
                "Latest_Close": round(float(close.iloc[-1]), 2),
                "Min_Close": round(float(close.min()), 2),
                "Max_Close": round(float(close.max()), 2),
                "Total_Return_Pct": round(float(total_return_pct), 2),
                "CAGR_Pct": round(float(cagr_pct), 2),
                "Annual_Volatility_Pct": round(float(ann_vol_pct), 2),
                "Latest_Volatility_21d_Pct": round(latest_vol_21d, 2),
                "Return_Vol_Ratio": round(float(sharpe_proxy), 2),
                "Max_Drawdown_Pct": round(float(max_drawdown_pct), 2),
                "Latest_RSI_14": round(latest_rsi, 2),
                "Avg_Daily_Volume": int(df["Volume"].mean()),
            }
        )

    return pd.DataFrame(rows).sort_values("Total_Return_Pct", ascending=False).reset_index(drop=True)
