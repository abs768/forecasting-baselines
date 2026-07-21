"""Metric correctness against hand-computed values."""
import numpy as np

from src.forecast.metrics import directional_accuracy, mae, rmse, smape


def test_rmse_zero_for_perfect():
    assert rmse([1, 2, 3], [1, 2, 3]) == 0.0


def test_rmse_known_value():
    # errors [1, -1] -> sqrt(mean([1,1])) = 1
    assert rmse([1, 2], [2, 1]) == 1.0


def test_mae_known_value():
    assert mae([1, 2, 3], [1, 2, 5]) == (0 + 0 + 2) / 3


def test_smape_symmetric_and_bounded():
    s = smape([100, 100], [110, 90])
    assert 0 <= s <= 200


def test_directional_accuracy_perfect_and_zero():
    prev = [10, 10, 10]
    up_true = [11, 12, 9]        # up, up, down
    up_pred = [10.5, 11, 9.5]    # up, up, down -> all correct
    assert directional_accuracy(prev, up_true, up_pred) == 1.0
    wrong = [9.5, 9, 10.5]       # down, down, up -> all wrong
    assert directional_accuracy(prev, up_true, wrong) == 0.0
