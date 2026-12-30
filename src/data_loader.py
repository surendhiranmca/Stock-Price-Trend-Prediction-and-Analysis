"""Data collection and cleaning module using Yahoo Finance (yfinance)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

from .config import HISTORY_YEARS, RAW_DATA_DIR, ensure_directories, ticker_slug

logger = logging.getLogger(__name__)

REQUIRED_COLS = ["Open", "High", "Low", "Close", "Volume"]


def clean_ohlcv(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Normalize columns, remove duplicates/nulls, and sort chronologically."""
    if df is None or df.empty:
        raise ValueError(f"Empty DataFrame received for ticker {ticker}.")

    df = df.copy()

    # Handle MultiIndex columns produced by newer yfinance versions
    if isinstance(df.columns, pd.MultiIndex):
        if ticker in df.columns.get_level_values(-1):
            df = df.xs(ticker, axis=1, level=-1)
        elif ticker in df.columns.get_level_values(0):
            df = df.xs(ticker, axis=1, level=0)
        else:
            df.columns = df.columns.get_level_values(0)

    df.columns = [str(col).strip().title() for col in df.columns]

    # Prefer Close; fall back to Adj Close if Close is absent
    if "Close" not in df.columns and "Adj Close" in df.columns:
        df["Close"] = df["Adj Close"]

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} for ticker {ticker}. Found: {list(df.columns)}")

    df = df[REQUIRED_COLS].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"

    # Coerce numeric types
    for col in REQUIRED_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Sort chronologically and deduplicate dates
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    # Handle missing values without forward-peeking into the future
    df = df.ffill().dropna(subset=["Close"])
    df["Volume"] = df["Volume"].fillna(0).astype("int64")

    return df


def raw_csv_path(ticker: str) -> Path:
    return RAW_DATA_DIR / f"{ticker_slug(ticker)}_raw.csv"


def download_stock_data(
    ticker: str,
    years: int = HISTORY_YEARS,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download historical OHLCV data for a ticker and cache it as CSV."""
    ensure_directories()
    csv_path = raw_csv_path(ticker)

    if csv_path.exists() and not force_refresh:
        df = pd.read_csv(csv_path, index_col="Date", parse_dates=True)
        return clean_ohlcv(df, ticker)

    end_date = datetime.now()
    start_date = end_date - timedelta(days=int(365.25 * years) + 10)

    logger.info("Downloading %s from Yahoo Finance (%s to %s)...", ticker, start_date.date(), end_date.date())
    raw = yf.download(
        ticker,
        start=start_date.strftime("%Y-%m-%d"),
        end=end_date.strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=True,
        progress=False,
    )

    cleaned = clean_ohlcv(raw, ticker)
    cleaned.to_csv(csv_path)
    return cleaned


def load_all_stocks(
    tickers: list[str],
    years: int = HISTORY_YEARS,
    force_refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Download or load cached OHLCV data for multiple tickers."""
    datasets: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        datasets[ticker] = download_stock_data(ticker, years=years, force_refresh=force_refresh)
    return datasets
