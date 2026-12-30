"""Publication-quality Matplotlib charts saved to outputs/graphs/."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import GRAPHS_DIR, ensure_directories, ticker_slug

# Clean dark-accented light-paper styling suitable for both GitHub README and PDF report
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E1",
    }
)

PALETTE = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]


def save_company_eda_chart(ticker: str, name: str, df: pd.DataFrame) -> Path:
    """Create a 3-panel EDA chart: Close+SMAs, RSI(14), and Volume."""
    ensure_directories()
    out_path = GRAPHS_DIR / f"{ticker_slug(ticker)}_eda.png"

    fig, axes = plt.subplots(
        3, 1, figsize=(12, 8.2), sharex=True, gridspec_kw={"height_ratios": [2.6, 1.0, 0.9]}
    )

    # Panel 1: Price + Moving Averages
    ax1 = axes[0]
    ax1.plot(df.index, df["Close"], label="Close Price", color="#1E293B", linewidth=1.4)
    ax1.plot(df.index, df["SMA_20"], label="SMA 20", color="#2563EB", linewidth=1.1, alpha=0.85)
    ax1.plot(df.index, df["SMA_50"], label="SMA 50", color="#F59E0B", linewidth=1.1, alpha=0.9)
    ax1.plot(df.index, df["SMA_200"], label="SMA 200", color="#EF4444", linewidth=1.2, alpha=0.85)
    ax1.set_title(f"{name} ({ticker}) — 5-Year Price, Moving Averages, RSI & Volume")
    ax1.set_ylabel("Price (INR)")
    ax1.legend(loc="upper left", ncol=4, fontsize=9)

    # Panel 2: RSI (14)
    ax2 = axes[1]
    ax2.plot(df.index, df["RSI_14"], color="#7C3AED", linewidth=1.1, label="RSI (14)")
    ax2.axhline(70, color="#EF4444", linestyle="--", linewidth=0.9, label="Overbought (70)")
    ax2.axhline(30, color="#10B981", linestyle="--", linewidth=0.9, label="Oversold (30)")
    ax2.fill_between(df.index, df["RSI_14"], 70, where=(df["RSI_14"] >= 70), color="#EF4444", alpha=0.15)
    ax2.fill_between(df.index, df["RSI_14"], 30, where=(df["RSI_14"] <= 30), color="#10B981", alpha=0.15)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("RSI")
    ax2.legend(loc="upper left", ncol=3, fontsize=8)

    # Panel 3: Volume
    ax3 = axes[2]
    ax3.bar(df.index, df["Volume"] / 1e6, color="#64748B", alpha=0.65, width=1.5)
    ax3.set_ylabel("Volume (M)")
    ax3.set_xlabel("Date")
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_normalized_comparison_chart(
    enriched_datasets: dict[str, pd.DataFrame],
    company_meta: dict[str, dict[str, str]],
) -> Path:
    """Plot normalized closing prices (Base = 100) for all selected companies."""
    ensure_directories()
    out_path = GRAPHS_DIR / "company_normalized_comparison.png"

    fig, ax = plt.subplots(figsize=(12, 5.2))
    for idx, (ticker, df) in enumerate(enriched_datasets.items()):
        color = PALETTE[idx % len(PALETTE)]
        label = f"{company_meta[ticker]['name']} ({ticker})"
        ax.plot(df.index, df["Normalized_Close"], label=label, color=color, linewidth=1.6)

    ax.axhline(100, color="#64748B", linestyle="--", linewidth=0.9, label="Start Baseline (100)")
    ax.set_title("5-Year Normalized Stock Price Comparison (Base = 100)")
    ax.set_ylabel("Normalized Price Index")
    ax.set_xlabel("Date")
    ax.legend(loc="upper left", ncol=3, fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_volatility_comparison_chart(
    enriched_datasets: dict[str, pd.DataFrame],
    company_meta: dict[str, dict[str, str]],
) -> Path:
    """Plot rolling 21-day annualized volatility across all companies."""
    ensure_directories()
    out_path = GRAPHS_DIR / "company_volatility_comparison.png"

    fig, ax = plt.subplots(figsize=(12, 4.8))
    for idx, (ticker, df) in enumerate(enriched_datasets.items()):
        color = PALETTE[idx % len(PALETTE)]
        ax.plot(df.index, df["Volatility_21d"], label=company_meta[ticker]["name"], color=color, linewidth=1.2, alpha=0.88)

    ax.set_title("Rolling 21-Day Annualized Volatility (%)")
    ax.set_ylabel("Volatility (%)")
    ax.set_xlabel("Date")
    ax.legend(loc="upper right", ncol=5, fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_correlation_heatmap(
    enriched_datasets: dict[str, pd.DataFrame],
    company_meta: dict[str, dict[str, str]],
) -> Path:
    """Save daily-return correlation matrix heatmap."""
    ensure_directories()
    out_path = GRAPHS_DIR / "return_correlation_heatmap.png"

    returns_df = pd.DataFrame(
        {company_meta[t]["name"]: df["Daily_Return"] for t, df in enriched_datasets.items()}
    ).dropna()
    corr = returns_df.corr()

    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(corr.values, cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson Correlation")

    labels = list(corr.columns)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_yticklabels(labels)

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr.values[i, j]
            text_color = "white" if val > 0.65 else "#0F172A"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontweight="bold")

    ax.set_title("Daily Return Correlation Matrix (5 Years)")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_prediction_chart(
    ticker: str,
    name: str,
    dates: pd.DatetimeIndex,
    actual: np.ndarray,
    lstm_pred: np.ndarray,
    baseline_pred: np.ndarray,
    lstm_metrics: dict[str, float],
    baseline_metrics: dict[str, float],
) -> Path:
    """Plot Actual vs LSTM Predicted vs Yesterday's-Price Baseline on the test period."""
    ensure_directories()
    out_path = GRAPHS_DIR / f"{ticker_slug(ticker)}_actual_vs_predicted.png"

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.5, 1.0]}
    )

    ax1.plot(dates, actual, label="Actual Close", color="#0F172A", linewidth=1.7)
    ax1.plot(
        dates,
        lstm_pred,
        label=f"LSTM Predicted (RMSE: {lstm_metrics['RMSE']:.2f}, MAE: {lstm_metrics['MAE']:.2f})",
        color="#2563EB",
        linewidth=1.5,
    )
    ax1.plot(
        dates,
        baseline_pred,
        label=f"Yesterday Baseline (RMSE: {baseline_metrics['RMSE']:.2f}, MAE: {baseline_metrics['MAE']:.2f})",
        color="#F59E0B",
        linewidth=1.1,
        linestyle="--",
        alpha=0.85,
    )
    ax1.set_title(f"{name} ({ticker}) — Test Set: Actual vs LSTM vs Yesterday's-Price Baseline")
    ax1.set_ylabel("Close Price (INR)")
    ax1.legend(loc="best", fontsize=9)

    # Panel 2: Prediction errors
    lstm_err = lstm_pred - actual
    base_err = baseline_pred - actual
    ax2.plot(dates, lstm_err, color="#2563EB", linewidth=1.0, alpha=0.9, label="LSTM Error (Pred - Actual)")
    ax2.plot(dates, base_err, color="#F59E0B", linewidth=0.9, linestyle="--", alpha=0.75, label="Baseline Error")
    ax2.axhline(0, color="#0F172A", linewidth=0.8)
    ax2.set_ylabel("Error (INR)")
    ax2.set_xlabel("Test Date")
    ax2.legend(loc="best", fontsize=8)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_training_loss_chart(ticker: str, name: str, history_dict: dict[str, list[float]]) -> Path:
    """Plot LSTM training vs validation MSE loss curve."""
    ensure_directories()
    out_path = GRAPHS_DIR / f"{ticker_slug(ticker)}_loss_curve.png"

    epochs = range(1, len(history_dict["loss"]) + 1)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(epochs, history_dict["loss"], label="Training Loss (MSE)", color="#2563EB", linewidth=1.8)
    if "val_loss" in history_dict:
        ax.plot(epochs, history_dict["val_loss"], label="Validation Loss (MSE)", color="#EF4444", linewidth=1.8)
    ax.set_title(f"{name} ({ticker}) — LSTM Training & Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Huber Loss (Scaled Log-Returns)")
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_model_comparison_bar_chart(metrics_dict: dict[str, dict]) -> Path:
    """Grouped bar chart comparing LSTM vs Yesterday's-Price Baseline RMSE & MAE across companies."""
    ensure_directories()
    out_path = GRAPHS_DIR / "model_vs_baseline_comparison.png"

    names = [m["company"] for m in metrics_dict.values()]
    lstm_rmse = [m["lstm_metrics"]["RMSE"] for m in metrics_dict.values()]
    base_rmse = [m["baseline_metrics"]["RMSE"] for m in metrics_dict.values()]
    lstm_mae = [m["lstm_metrics"]["MAE"] for m in metrics_dict.values()]
    base_mae = [m["baseline_metrics"]["MAE"] for m in metrics_dict.values()]

    x = np.arange(len(names))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    b1 = ax1.bar(x - w / 2, lstm_rmse, w, label="LSTM", color="#2563EB")
    b2 = ax1.bar(x + w / 2, base_rmse, w, label="Yesterday Baseline", color="#F59E0B")
    ax1.set_title("RMSE Comparison (Lower is Better)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15)
    ax1.set_ylabel("RMSE (INR)")
    ax1.legend()
    ax1.bar_label(b1, fmt="%.1f", padding=2, fontsize=8)
    ax1.bar_label(b2, fmt="%.1f", padding=2, fontsize=8)

    b3 = ax2.bar(x - w / 2, lstm_mae, w, label="LSTM", color="#10B981")
    b4 = ax2.bar(x + w / 2, base_mae, w, label="Yesterday Baseline", color="#F59E0B")
    ax2.set_title("MAE Comparison (Lower is Better)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=15)
    ax2.set_ylabel("MAE (INR)")
    ax2.legend()
    ax2.bar_label(b3, fmt="%.1f", padding=2, fontsize=8)
    ax2.bar_label(b4, fmt="%.1f", padding=2, fontsize=8)

    fig.suptitle("LSTM vs 'Yesterday's Price' Naive Baseline Across All Companies", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
