"""Forecast error metrics: RMSE, MAE, SMAPE, and directional accuracy."""
import numpy as np


def rmse(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def smape(y_true, y_pred):
    """Symmetric MAPE in percent; robust to zeros in the denominator."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = (np.abs(y_true) + np.abs(y_pred))
    denom = np.where(denom == 0, 1.0, denom)
    return float(100.0 * np.mean(2.0 * np.abs(y_pred - y_true) / denom))


def directional_accuracy(prev_close, y_true, y_pred):
    """
    Fraction of days where the predicted direction (up/down vs today's close)
    matches the realized direction. This is what a trading signal cares about.
    """
    prev_close = np.asarray(prev_close, float)
    true_dir = np.sign(np.asarray(y_true, float) - prev_close)
    pred_dir = np.sign(np.asarray(y_pred, float) - prev_close)
    mask = true_dir != 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(true_dir[mask] == pred_dir[mask]))
