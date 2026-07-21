"""
Run the full baseline comparison: fetch/build the panel, engineer features,
walk-forward evaluate every model, break results down by volatility regime,
run a feature ablation on the best learned model, and write a Markdown report.

    python -m src.forecast.run                 # real data (yfinance + FRED)
    python -m src.forecast.run --synthetic     # offline documented simulation
"""
import argparse
import os

import numpy as np
import pandas as pd

from src.forecast import walkforward as wf
from src.forecast.data import fetch, synthetic
from src.forecast.features import FEATURE_COLS, build_features
from src.forecast.models import (
    ALL_MODELS, LinearModel, NaiveModel, XGBoostModel,
)


def regime_breakdown(df, models, n_folds=6):
    """Average RMSE-vs-naive within high- vs low-volatility regimes."""
    folds = wf.make_folds(df, n_folds=n_folds)
    out = {}
    for regime in ("low_vol", "high_vol"):
        sub = df[df["regime"] == regime]
        rows = []
        for m in models:
            rows.extend(wf.evaluate_model(m, sub, folds))
        if rows:
            out[regime] = wf.summarize(pd.DataFrame(rows))
    return out


def feature_ablation(df, model_cls, n_folds=6):
    """Drop each feature group; report RMSE change vs the full feature set."""
    folds = wf.make_folds(df, n_folds=n_folds)
    full = pd.DataFrame(wf.evaluate_model(model_cls, df, folds))
    base = full["rmse"].mean()
    groups = {
        "no_macro": ["dgs10", "dgs10_chg"],
        "no_volatility": ["vol10", "vol20"],
        "no_momentum": ["momentum10", "ret5", "ma_ratio5", "ma_ratio20"],
    }
    rows = [{"variant": "full", "rmse": base, "delta_pct": 0.0}]
    import src.forecast.features as F
    original = F.FEATURE_COLS
    for label, drop in groups.items():
        F.FEATURE_COLS = [c for c in original if c not in drop]
        try:
            r = pd.DataFrame(wf.evaluate_model(model_cls, df, folds))
            rmse = r["rmse"].mean()
            rows.append({"variant": label, "rmse": rmse,
                         "delta_pct": (rmse - base) / base * 100.0})
        finally:
            F.FEATURE_COLS = original
    return pd.DataFrame(rows)


def render_report(summary, regimes, ablation, meta):
    L = []
    a = L.append
    a("# Financial Forecasting — Baseline Comparison\n")
    a(f"Next-day close-price forecasting on {meta['n_tickers']} equities, "
      f"{meta['start']}–{meta['end']} ({meta['n_rows']:,} rows), "
      f"walk-forward over {meta['n_folds']} folds.\n")
    a("_Naive is the random-walk benchmark (tomorrow = today). "
      "Positive `rmse_vs_naive_pct` means the model beats it._\n")

    a("## Walk-forward results (averaged across folds)\n")
    a("| Model | RMSE | MAE | SMAPE% | Dir. acc | RMSE vs naive |")
    a("|---|---:|---:|---:|---:|---:|")
    for _, r in summary.iterrows():
        a(f"| {r['model']} | {r['rmse']:.3f} | {r['mae']:.3f} | {r['smape']:.2f} "
          f"| {r['dir_acc']*100:.1f}% | {r['rmse_vs_naive_pct']:+.2f}% |")
    a("")

    best = summary.iloc[0]
    a(f"**Best model: `{best['model']}`** — "
      f"{best['rmse_vs_naive_pct']:+.2f}% RMSE vs naive, "
      f"{best['dir_acc']*100:.1f}% directional accuracy.\n")

    a("## By volatility regime (RMSE vs naive)\n")
    a("| Model | Low-vol | High-vol |")
    a("|---|---:|---:|")
    lo = regimes.get("low_vol"); hi = regimes.get("high_vol")
    if lo is not None and hi is not None:
        lo_map = dict(zip(lo["model"], lo["rmse_vs_naive_pct"]))
        hi_map = dict(zip(hi["model"], hi["rmse_vs_naive_pct"]))
        for m in summary["model"]:
            a(f"| {m} | {lo_map.get(m, float('nan')):+.2f}% | {hi_map.get(m, float('nan')):+.2f}% |")
    a("")

    a("## Feature ablation (best learned model, RMSE change vs full set)\n")
    a("| Variant | RMSE | Δ vs full |")
    a("|---|---:|---:|")
    for _, r in ablation.iterrows():
        a(f"| {r['variant']} | {r['rmse']:.3f} | {r['delta_pct']:+.2f}% |")
    a("")
    a("_A positive Δ means removing that feature group made RMSE worse "
      "(the group was helping)._")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n_folds", type=int, default=6)
    ap.add_argument("--start", default="2009-01-01")
    ap.add_argument("--end", default="2025-01-01")
    ap.add_argument("--out", default="reports/summary.md")
    args = ap.parse_args()

    panel = synthetic() if args.synthetic else fetch(args.start, args.end)
    df = build_features(panel)

    results = wf.run_all(df, ALL_MODELS, n_folds=args.n_folds)
    summary = wf.summarize(results)

    learned = [m for m in ALL_MODELS if m not in (NaiveModel,)]
    regimes = regime_breakdown(df, ALL_MODELS, n_folds=args.n_folds)
    # ablate the best *learned* tabular model (linear or xgboost)
    best_learned = LinearModel
    for _, r in summary.iterrows():
        if r["model"] in ("linear", "xgboost"):
            best_learned = LinearModel if r["model"] == "linear" else XGBoostModel
            break
    ablation = feature_ablation(df, best_learned, n_folds=args.n_folds)

    meta = {"n_tickers": df["ticker"].nunique(), "n_rows": len(df),
            "start": args.start[:4], "end": args.end[:4], "n_folds": args.n_folds}
    report = render_report(summary, regimes, ablation, meta)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(report)
    print(report)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
