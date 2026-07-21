"""
Walk-forward (expanding-window) evaluation.

Time is respected strictly: for each fold the model trains on everything before
a cutoff date and is scored on the next block of unseen days. No future row ever
informs a past prediction — the anti-leakage guarantee this whole project exists
to demonstrate.
"""
import numpy as np
import pandas as pd

from src.forecast import metrics as M


def make_folds(df, n_folds=6, min_train_frac=0.4):
    """Return a list of (train_end_date, test_start, test_end) by calendar date."""
    dates = np.sort(df["date"].unique())
    start_i = int(len(dates) * min_train_frac)
    edges = np.linspace(start_i, len(dates) - 1, n_folds + 1).astype(int)
    folds = []
    for k in range(n_folds):
        train_end = dates[edges[k]]
        test_start = dates[edges[k] + 1] if edges[k] + 1 < len(dates) else dates[edges[k]]
        test_end = dates[edges[k + 1]]
        folds.append((train_end, test_start, test_end))
    return folds


def evaluate_model(model_cls, df, folds, feature_subset=None):
    """
    Train/score one model across folds. Returns per-fold metric rows.
    `feature_subset` (list) enables ablation by temporarily masking features.
    """
    rows = []
    for fi, (train_end, test_start, test_end) in enumerate(folds):
        train = df[df["date"] <= train_end]
        test = df[(df["date"] >= test_start) & (df["date"] <= test_end)]
        if len(train) < 100 or len(test) < 20:
            continue

        model = model_cls()
        model.fit(train)
        pred = model.predict(test)

        y = test["target"].to_numpy(float)          # next-day close
        prev = test["close"].to_numpy(float)         # today's close
        rows.append({
            "model": model.name, "fold": fi,
            "n_test": len(test),
            "rmse": M.rmse(y, pred),
            "mae": M.mae(y, pred),
            "smape": M.smape(y, pred),
            "dir_acc": M.directional_accuracy(prev, y, pred),
        })
    return rows


def run_all(df, models, n_folds=6):
    folds = make_folds(df, n_folds=n_folds)
    all_rows = []
    for m in models:
        all_rows.extend(evaluate_model(m, df, folds))
    return pd.DataFrame(all_rows)


def summarize(results):
    """Average each metric across folds per model, plus improvement over naive."""
    agg = results.groupby("model").agg(
        rmse=("rmse", "mean"), mae=("mae", "mean"),
        smape=("smape", "mean"), dir_acc=("dir_acc", "mean"),
        folds=("fold", "count"),
    ).reset_index()
    naive_rmse = agg.loc[agg["model"] == "naive", "rmse"]
    base = float(naive_rmse.iloc[0]) if len(naive_rmse) else np.nan
    agg["rmse_vs_naive_pct"] = (base - agg["rmse"]) / base * 100.0  # + = better
    return agg.sort_values("rmse").reset_index(drop=True)
