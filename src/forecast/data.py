"""
Build a daily equity panel from public sources (yfinance) plus a macro series
from FRED (10-year Treasury yield) — mirroring the multi-source setup of the
research pipeline (Stooq / yfinance / FRED).

Data is cached to data/ on first fetch so downstream runs are reproducible and
offline. A documented synthetic fallback lets tests and CI run without network.
"""
import io
import os

import numpy as np
import pandas as pd

# 20 liquid large-caps across sectors (the "20 stocks" universe).
UNIVERSE = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "JPM", "JNJ", "V", "PG",
    "XOM", "HD", "KO", "PEP", "DIS", "CSCO", "INTC", "WMT", "BA", "CAT",
]
CACHE = os.path.join(os.path.dirname(__file__), "..", "..", "data")


def _fred_dgs10(start, end):
    """10-year Treasury yield from FRED (public CSV, no key needed)."""
    import urllib.request
    url = (f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10"
           f"&cosd={start}&coed={end}")
    raw = urllib.request.urlopen(url, timeout=30).read().decode()
    df = pd.read_csv(io.StringIO(raw))
    df.columns = ["date", "dgs10"]
    df["date"] = pd.to_datetime(df["date"])
    df["dgs10"] = pd.to_numeric(df["dgs10"], errors="coerce")
    return df.set_index("date")["dgs10"]


def fetch(start="2009-01-01", end="2025-01-01", tickers=None, cache=True):
    """
    Return a long DataFrame: [date, ticker, close, dgs10].
    Downloads once, then reads from cache.
    """
    tickers = tickers or UNIVERSE
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"panel_{start}_{end}.parquet")
    if cache and os.path.exists(path):
        return pd.read_parquet(path)

    import yfinance as yf
    prices = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True)["Close"]
    prices = prices.dropna(how="all")
    macro = _fred_dgs10(start, end).reindex(prices.index).ffill()

    frames = []
    for tk in tickers:
        if tk not in prices.columns:
            continue
        s = prices[tk].dropna()
        frames.append(pd.DataFrame({
            "date": s.index, "ticker": tk, "close": s.values,
            "dgs10": macro.reindex(s.index).ffill().values,
        }))
    panel = pd.concat(frames, ignore_index=True)
    if cache:
        panel.to_parquet(path)
    return panel


def synthetic(n_days=3000, n_tickers=20, seed=42):
    """
    Documented synthetic panel: geometric random walk with mild, regime-varying
    drift and a macro series. Used for tests/CI. Because daily prices are close
    to a random walk here, naive is (correctly) a strong baseline — matching the
    real-data finding.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2013-01-01", periods=n_days)
    dgs10 = 2.0 + np.cumsum(rng.normal(0, 0.02, n_days)).clip(-1.5, 3.0)
    frames = []
    for i in range(n_tickers):
        vol = rng.uniform(0.01, 0.02)
        drift = rng.normal(0.0003, 0.0002)
        rets = rng.normal(drift, vol, n_days)
        # inject volatility regimes
        regime = (np.sin(np.linspace(0, 6 * np.pi, n_days)) > 0.5)
        rets[regime] *= 2.2
        close = 50 * np.exp(np.cumsum(rets))
        frames.append(pd.DataFrame({
            "date": dates, "ticker": f"SYN{i:02d}", "close": close, "dgs10": dgs10,
        }))
    return pd.concat(frames, ignore_index=True)
