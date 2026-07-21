# Financial Forecasting — Baseline Comparison

Next-day close-price forecasting on 20 equities, 2009–2025 (79,249 rows), walk-forward over 6 folds.

_Naive is the random-walk benchmark (tomorrow = today). Positive `rmse_vs_naive_pct` means the model beats it._

## Walk-forward results (averaged across folds)

| Model | RMSE | MAE | SMAPE% | Dir. acc | RMSE vs naive |
|---|---:|---:|---:|---:|---:|
| naive | 2.410 | 1.355 | 1.20 | 0.0% | +0.00% |
| linear | 2.414 | 1.355 | 1.20 | 51.9% | -0.17% |
| lstm | 2.493 | 1.404 | 1.24 | 48.7% | -3.46% |
| xgboost | 2.693 | 1.582 | 1.38 | 51.3% | -11.75% |
| moving_avg | 3.509 | 2.047 | 1.80 | 50.6% | -45.63% |

**Best model: `naive`** — +0.00% RMSE vs naive, 0.0% directional accuracy.

## By volatility regime (RMSE vs naive)

| Model | Low-vol | High-vol |
|---|---:|---:|
| naive | +0.00% | +0.00% |
| linear | -0.13% | -0.30% |
| lstm | -4.36% | -6.15% |
| xgboost | -0.66% | -32.25% |
| moving_avg | -33.73% | -54.96% |

## Feature ablation (best learned model, RMSE change vs full set)

| Variant | RMSE | Δ vs full |
|---|---:|---:|
| full | 2.414 | +0.00% |
| no_macro | 2.413 | -0.04% |
| no_volatility | 2.412 | -0.08% |
| no_momentum | 2.412 | -0.06% |

_A positive Δ means removing that feature group made RMSE worse (the group was helping)._