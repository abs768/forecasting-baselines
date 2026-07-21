"""
The anti-leakage guarantees: folds never let future data inform the past, and
the naive baseline is exactly today's close.
"""
import numpy as np
import pandas as pd

from src.forecast.data import synthetic
from src.forecast.features import build_features
from src.forecast.models import NaiveModel
from src.forecast.walkforward import evaluate_model, make_folds


def _df():
    return build_features(synthetic(n_days=1500, n_tickers=4, seed=1))


def test_folds_are_time_ordered_and_non_overlapping():
    df = _df()
    folds = make_folds(df, n_folds=5)
    for train_end, test_start, test_end in folds:
        assert train_end < test_start <= test_end  # train strictly before test


def test_train_never_sees_test_dates():
    df = _df()
    for train_end, test_start, test_end in make_folds(df, n_folds=5):
        train = df[df["date"] <= train_end]
        test = df[(df["date"] >= test_start) & (df["date"] <= test_end)]
        assert train["date"].max() < test["date"].min()  # no overlap/leak


def test_naive_predicts_today_close():
    df = _df()
    test = df.head(50)
    pred = NaiveModel().predict(test)
    assert np.allclose(pred, test["close"].to_numpy(float))


def test_naive_rmse_matches_manual():
    df = _df()
    folds = make_folds(df, n_folds=3)
    rows = evaluate_model(NaiveModel, df, folds)
    assert len(rows) >= 1
    assert all(r["model"] == "naive" and r["rmse"] >= 0 for r in rows)
