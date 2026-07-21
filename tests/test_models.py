"""Every model produces finite predictions of the right shape on real-ish data."""
import numpy as np
import pytest

from src.forecast.data import synthetic
from src.forecast.features import build_features
from src.forecast.models import (
    LinearModel, LSTMModel, MovingAverageModel, NaiveModel, XGBoostModel,
)

DF = build_features(synthetic(n_days=1200, n_tickers=4, seed=2))
TRAIN = DF[DF["date"] < DF["date"].quantile(0.7)]
TEST = DF[DF["date"] >= DF["date"].quantile(0.7)]


@pytest.mark.parametrize("cls", [NaiveModel, MovingAverageModel, LinearModel, XGBoostModel])
def test_tabular_models_predict_finite_levels(cls):
    m = cls().fit(TRAIN)
    pred = m.predict(TEST)
    assert pred.shape == (len(TEST),)
    assert np.isfinite(pred).all()
    assert (pred > 0).mean() > 0.95  # price levels are positive


def test_lstm_trains_and_predicts():
    m = LSTMModel(seq_len=8, hidden=16, epochs=2, seed=0).fit(TRAIN)
    pred = m.predict(TEST)
    assert pred.shape == (len(TEST),)
    assert np.isfinite(pred).all()


def test_ablation_actually_changes_feature_set():
    # Reassigning features.FEATURE_COLS must be visible to the models.
    import src.forecast.features as F
    original = F.FEATURE_COLS
    try:
        F.FEATURE_COLS = ["ret1", "vol10"]
        m = LinearModel().fit(TRAIN)
        assert m.mu.shape == (2,)  # standardizer saw only 2 features
    finally:
        F.FEATURE_COLS = original
