"""
Leakage-safe feature engineering for next-day close-price forecasting.

Every feature at row t uses only information available up to and including day t;
the target is day t+1's close. Rolling windows use only past data (no centering,
no look-ahead), which is the whole point of a leakage-safe pipeline.
"""
import numpy as np
import pandas as pd

FEATURE_COLS = [
    "ret1", "ret5", "vol10", "vol20", "ma_ratio5", "ma_ratio20",
    "momentum10", "dgs10", "dgs10_chg",
]


def build_features(panel):
    """
    Input: long panel [date, ticker, close, dgs10].
    Output: same rows with engineered features + `target` (next-day close) and
    `target_ret` (next-day return), grouped per ticker with warmup rows dropped.
    """
    out = []
    for tk, g in panel.sort_values("date").groupby("ticker"):
        g = g.copy()
        close = g["close"]
        ret = close.pct_change()

        g["ret1"] = ret
        g["ret5"] = close.pct_change(5)
        g["vol10"] = ret.rolling(10).std()
        g["vol20"] = ret.rolling(20).std()
        g["ma_ratio5"] = close / close.rolling(5).mean() - 1.0
        g["ma_ratio20"] = close / close.rolling(20).mean() - 1.0
        g["momentum10"] = close / close.shift(10) - 1.0
        g["dgs10_chg"] = g["dgs10"].diff()

        # targets (next day) — the only forward-looking columns, by construction
        g["target"] = close.shift(-1)
        g["target_ret"] = ret.shift(-1)

        # volatility regime from PAST volatility only (for regime analysis)
        g["regime"] = np.where(g["vol20"] > g["vol20"].rolling(60).median(), "high_vol", "low_vol")

        out.append(g)

    df = pd.concat(out, ignore_index=True)
    df = df.dropna(subset=FEATURE_COLS + ["target", "target_ret"]).reset_index(drop=True)
    return df
