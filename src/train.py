"""End-to-end training pipeline: download -> indicators -> train LSTM -> evaluate -> save graphs."""

from __future__ import annotations

import json
import logging
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from .config import (
    COMPANIES,
    LOOKBACK_WINDOW,
    LSTM_BATCH_SIZE,
    LSTM_EPOCHS,
    METRICS_PATH,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    SUMMARY_CSV_PATH,
    TRAIN_SPLIT_RATIO,
    ensure_directories,
    ticker_slug,
)
from .data_loader import load_all_stocks
from .indicators import add_technical_indicators, build_company_summary
from .model_utils import (
    build_lstm_model,
    evaluate_predictions,
    predict_next_day,
    prepare_time_series_data,
    reconstruct_prices,
    set_reproducibility,
)
from .visualize import (
    save_company_eda_chart,
    save_correlation_heatmap,
    save_model_comparison_bar_chart,
    save_normalized_comparison_chart,
    save_prediction_chart,
    save_training_loss_chart,
    save_volatility_comparison_chart,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def run_pipeline(force_refresh: bool = False) -> dict[str, dict]:
    """Execute the full stock trend analysis and LSTM training pipeline."""
    ensure_directories()
    set_reproducibility(RANDOM_SEED)

    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    tickers = list(COMPANIES.keys())
    logger.info("Loading 5 years of historical stock data for: %s", ", ".join(tickers))
    raw_datasets = load_all_stocks(tickers, force_refresh=force_refresh)

    enriched_datasets: dict[str, pd.DataFrame] = {}
    for ticker, raw_df in raw_datasets.items():
        enriched = add_technical_indicators(raw_df)
        enriched.to_csv(PROCESSED_DATA_DIR / f"{ticker_slug(ticker)}_processed.csv")
        enriched_datasets[ticker] = enriched
        save_company_eda_chart(ticker, COMPANIES[ticker]["name"], enriched)
        logger.info("Processed %s (%d rows, %s to %s)", ticker, len(enriched), enriched.index[0].date(), enriched.index[-1].date())

    summary_df = build_company_summary(enriched_datasets, COMPANIES)
    summary_df.to_csv(SUMMARY_CSV_PATH, index=False)

    # Cross-company comparison visuals
    save_normalized_comparison_chart(enriched_datasets, COMPANIES)
    save_volatility_comparison_chart(enriched_datasets, COMPANIES)
    save_correlation_heatmap(enriched_datasets, COMPANIES)

    all_metrics: dict[str, dict] = {}
    for ticker, df in enriched_datasets.items():
        name = COMPANIES[ticker]["name"]
        slug = ticker_slug(ticker)
        logger.info("Training LSTM for %s (%s)...", name, ticker)
        set_reproducibility(RANDOM_SEED)

        split = prepare_time_series_data(df, lookback=LOOKBACK_WINDOW, train_ratio=TRAIN_SPLIT_RATIO)
        model = build_lstm_model(lookback=LOOKBACK_WINDOW)

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=0),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=0),
        ]

        history = model.fit(
            split.X_train,
            split.y_train,
            epochs=LSTM_EPOCHS,
            batch_size=LSTM_BATCH_SIZE,
            validation_split=0.1,
            callbacks=callbacks,
            shuffle=False,
            verbose=0,
        )

        pred_scaled = model.predict(split.X_test, verbose=0)
        lstm_pred = reconstruct_prices(pred_scaled, split.scaler, split.prev_close_test)

        prev_actual = split.baseline_pred
        lstm_metrics = evaluate_predictions(split.y_test_actual, lstm_pred, prev_actual=prev_actual)
        baseline_metrics = evaluate_predictions(split.y_test_actual, split.baseline_pred)

        # Save model weights & scaler (scaler fitted on train split ONLY)
        model_path = MODELS_DIR / f"{slug}_lstm.keras"
        scaler_path = MODELS_DIR / f"{slug}_scaler.joblib"
        model.save(model_path)
        joblib.dump(split.scaler, scaler_path)

        # Save test predictions CSV for fast dashboard loading
        preds_df = pd.DataFrame(
            {
                "Date": split.test_dates,
                "Actual_Close": np.round(split.y_test_actual, 2),
                "LSTM_Predicted": np.round(lstm_pred, 2),
                "Baseline_Yesterday": np.round(split.baseline_pred, 2),
                "LSTM_Error": np.round(lstm_pred - split.y_test_actual, 2),
                "Baseline_Error": np.round(split.baseline_pred - split.y_test_actual, 2),
            }
        )
        preds_df.to_csv(PROCESSED_DATA_DIR / f"{slug}_predictions.csv", index=False)

        # Next trading day prediction
        latest_close = float(df["Close"].dropna().iloc[-1])
        latest_date = str(df.index[-1].date())
        next_day_pred = predict_next_day(model, split.scaler, df["Close"], lookback=LOOKBACK_WINDOW)
        next_day_change = next_day_pred - latest_close
        next_day_change_pct = (next_day_change / latest_close) * 100.0

        # Plots
        save_prediction_chart(
            ticker=ticker,
            name=name,
            dates=split.test_dates,
            actual=split.y_test_actual,
            lstm_pred=lstm_pred,
            baseline_pred=split.baseline_pred,
            lstm_metrics=lstm_metrics,
            baseline_metrics=baseline_metrics,
        )
        hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
        save_training_loss_chart(ticker, name, hist_dict)

        all_metrics[ticker] = {
            "ticker": ticker,
            "company": name,
            "full_name": COMPANIES[ticker]["full_name"],
            "sector": COMPANIES[ticker]["sector"],
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "target_mode": "log_return",
            "scaler_type": "StandardScaler (train log-returns only)",
            "lookback_window": LOOKBACK_WINDOW,
            "train_ratio": TRAIN_SPLIT_RATIO,
            "epochs_run": len(history.history["loss"]),
            "total_records": int(len(df)),
            "train_records": int(split.split_index),
            "test_records": int(len(split.y_test_actual)),
            "data_start": str(df.index[0].date()),
            "data_end": latest_date,
            "test_start": str(split.test_dates[0].date()),
            "test_end": str(split.test_dates[-1].date()),
            "latest_close": round(latest_close, 2),
            "next_day_predicted_close": round(next_day_pred, 2),
            "next_day_change": round(next_day_change, 2),
            "next_day_change_pct": round(next_day_change_pct, 2),
            "lstm_metrics": lstm_metrics,
            "baseline_metrics": baseline_metrics,
            "lstm_beats_baseline_rmse": bool(lstm_metrics["RMSE"] < baseline_metrics["RMSE"]),
            "lstm_beats_baseline_mae": bool(lstm_metrics["MAE"] < baseline_metrics["MAE"]),
            "model_file": f"models/{slug}_lstm.keras",
            "scaler_file": f"models/{slug}_scaler.joblib",
            "history": hist_dict,
        }

        logger.info(
            "%s | LSTM RMSE=%.2f MAE=%.2f MAPE=%.2f%% | Baseline RMSE=%.2f MAE=%.2f | Next Day=%.2f (%.2f%%)",
            name,
            lstm_metrics["RMSE"],
            lstm_metrics["MAE"],
            lstm_metrics["MAPE_Pct"],
            baseline_metrics["RMSE"],
            baseline_metrics["MAE"],
            next_day_pred,
            next_day_change_pct,
        )

    save_model_comparison_bar_chart(all_metrics)

    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    logger.info("Saved metrics summary to %s", METRICS_PATH)
    return all_metrics


if __name__ == "__main__":
    run_pipeline(force_refresh=False)
