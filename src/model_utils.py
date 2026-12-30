"""Time-series splitting, scaling, sequence generation, baseline, LSTM model, and metrics.

Uses stationary daily log-returns with a train-only StandardScaler so the LSTM remains
robust even when test-period stock prices move outside the training-set min/max range
(avoiding the classic MinMaxScaler extrapolation failure on non-stationary price levels).
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from .config import LOOKBACK_WINDOW, RANDOM_SEED, TRAIN_SPLIT_RATIO


def set_reproducibility(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds for Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass


@dataclass
class TimeSeriesSplit:
    scaler: StandardScaler
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test_scaled: np.ndarray
    y_test_actual: np.ndarray
    prev_close_test: np.ndarray
    baseline_pred: np.ndarray
    split_index: int
    target_mode: str = "log_return"


def create_sequences(series: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert a 1D/2D scaled array into (X, y) supervised sequences."""
    X, y = [], []
    for i in range(lookback, len(series)):
        X.append(series[i - lookback : i, 0])
        y.append(series[i, 0])
    X_arr = np.asarray(X, dtype=np.float32).reshape(-1, lookback, 1)
    y_arr = np.asarray(y, dtype=np.float32)
    return X_arr, y_arr


def prepare_time_series_data(
    df: pd.DataFrame,
    lookback: int = LOOKBACK_WINDOW,
    train_ratio: float = TRAIN_SPLIT_RATIO,
) -> TimeSeriesSplit:
    """Chronologically split data, fit StandardScaler on training log-returns ONLY, and build sequences.

    Each target is the next day's log-return:
        r[t] = ln(Close[t] / Close[t - 1])
    Predicted closing prices are reconstructed strictly from the previous day's close:
        pred_close[t] = actual_close[t - 1] * exp(pred_r[t])
    The naive 'yesterday's price' baseline predicts r[t] = 0:
        baseline_pred[t] = actual_close[t - 1]
    """
    close_series = df["Close"].dropna().sort_index().astype(np.float64)
    log_ret_series = np.log(close_series / close_series.shift(1)).dropna()
    dates = log_ret_series.index
    close_aligned = close_series.loc[dates].values
    prev_close_aligned = close_series.shift(1).loc[dates].values
    ret_values = log_ret_series.values.reshape(-1, 1)

    split_idx = int(len(ret_values) * train_ratio)
    if split_idx <= lookback:
        raise ValueError(f"Training split ({split_idx}) must exceed lookback window ({lookback}).")

    train_rets = ret_values[:split_idx]
    test_close = close_aligned[split_idx:]
    test_prev_close = prev_close_aligned[split_idx:]

    # Fit scaler strictly on training log-returns to prevent data leakage
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(train_rets)
    scaled_test_window = scaler.transform(ret_values[split_idx - lookback :])

    X_train, y_train = create_sequences(scaled_train, lookback)
    X_test, y_test_scaled = create_sequences(scaled_test_window, lookback)

    # Naive 'yesterday's price' baseline aligned strictly to the exact same test dates
    baseline_pred = test_prev_close.copy()

    return TimeSeriesSplit(
        scaler=scaler,
        train_dates=dates[lookback:split_idx],
        test_dates=dates[split_idx:],
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test_scaled=y_test_scaled,
        y_test_actual=test_close,
        prev_close_test=test_prev_close,
        baseline_pred=baseline_pred,
        split_index=split_idx,
        target_mode="log_return",
    )


def reconstruct_prices(
    pred_scaled_returns: np.ndarray,
    scaler: StandardScaler,
    prev_close: np.ndarray,
) -> np.ndarray:
    """Convert scaled predicted log-returns back into predicted INR closing prices."""
    pred_log_ret = scaler.inverse_transform(np.asarray(pred_scaled_returns).reshape(-1, 1)).reshape(-1)
    # Guard against extreme numerical overflow while staying faithful to model output
    pred_log_ret = np.clip(pred_log_ret, -0.25, 0.25)
    return np.asarray(prev_close, dtype=np.float64).reshape(-1) * np.exp(pred_log_ret)


def build_lstm_model(lookback: int = LOOKBACK_WINDOW):
    """Build a compact, regularized, CPU-friendly stacked LSTM model for log-return forecasting."""
    from tensorflow.keras import Input, Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam

    model = Sequential(
        [
            Input(shape=(lookback, 1)),
            LSTM(units=64, return_sequences=True),
            Dropout(0.25),
            LSTM(units=32, return_sequences=False),
            Dropout(0.25),
            Dense(units=16, activation="relu"),
            Dense(units=1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=8e-4), loss="huber")
    return model


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prev_actual: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute regression error metrics (RMSE, MAE, MAPE, R²) and directional accuracy."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, np.nan, y_true))) * 100.0)
    r2 = float(r2_score(y_true, y_pred))

    metrics = {
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "MAPE_Pct": round(mape, 4),
        "R2": round(r2, 4),
    }

    if prev_actual is not None:
        prev_arr = np.asarray(prev_actual, dtype=np.float64).reshape(-1)
        actual_dir = np.sign(y_true - prev_arr)
        pred_dir = np.sign(y_pred - prev_arr)
        metrics["Directional_Accuracy_Pct"] = round(float(np.mean(actual_dir == pred_dir) * 100.0), 2)

    return metrics


def predict_next_day(
    model,
    scaler: StandardScaler,
    close_series: pd.Series,
    lookback: int = LOOKBACK_WINDOW,
) -> float:
    """Forecast the next trading day's closing price using the last `lookback` daily log-returns."""
    clean_close = close_series.dropna().astype(np.float64)
    log_rets = np.log(clean_close / clean_close.shift(1)).dropna().values[-lookback:].reshape(-1, 1)
    if len(log_rets) < lookback:
        raise ValueError(f"Need at least {lookback + 1} closing prices; got {len(clean_close)}.")
    scaled_recent = scaler.transform(log_rets).reshape(1, lookback, 1).astype(np.float32)
    pred_scaled = model.predict(scaled_recent, verbose=0)
    last_close = float(clean_close.iloc[-1])
    pred_price = reconstruct_prices(pred_scaled, scaler, np.array([last_close]))[0]
    return float(pred_price)
