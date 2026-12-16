# lstm-stock-return-forecast

Strict time-split LSTM for next-day stock return forecasting, written in PyTorch and demonstrated on AAPL daily data (2015-01-02 ~ 2026-12-14, 3005 trading days).

The point of this repo is **evaluation discipline**, not a profitable strategy: every step is causal, splits are chronological, the purge gap is explicit, and the LSTM is benchmarked against naive baselines on a test set it never saw.

## Quick start

```bash
pip install -r requirements.txt
python lstm_return_forecast.py                 # tries yfinance, falls back to data/aapl_daily.csv
python lstm_return_forecast.py --csv data/aapl_daily.csv
```

Outputs go to `results/`: `metrics.json`, `predictions_test.csv`, `train_history.csv`.

## Data

- Source: Yahoo Finance chart API (`query1.finance.yahoo.com/v8/finance/chart/AAPL`), daily bars, `adj_close` used for returns.
- Bundled file: `data/aapl_daily.csv` (columns `date, open, high, low, close, adj_close, volume`).
- Live download path uses `yfinance`; if Yahoo rate-limits the request the script automatically falls back to the bundled CSV.
- Daily log return: `r_t = ln(adj_close_t / adj_close_{t-1})`.

## Model and causal features

For target day `k` (predicting `r_k`), the LSTM receives the last `L = 20` trading days of 4 causal features:

| feature | definition (known at close of day t) |
|---|---|
| `ret` | `r_t` |
| `vol_5` | 5-day rolling std of `r` |
| `mom_20` | 20-day rolling sum of `r` |
| `vol_ratio` | `volume_t / MA20(volume) - 1` |

Architecture: 2-layer LSTM (hidden 32, dropout 0.1) -> LayerNorm -> Linear(32, 1). Target is standardized with training-split mean/std; MSE loss; AdamW (lr 1e-3, weight decay 1e-4); gradient clipping 1.0; early stopping on validation loss (patience 12).

## Strict time split

Split is by **target-day index** on the feature frame, never random:

- `i1 = floor(0.70 * N)`, `i2 = floor(0.85 * N)`
- train: `k in [L, i1)`
- **purge / embargo**: `L = 20` trading days dropped at each boundary (so no window and no label can straddle two splits)
- val: `k in [i1 + L, i2)`
- test: `k in [i2 + L, N)`

Scaling statistics are fit on train only. Training DataLoader shuffles samples *within* the train split only; val/test order is never shuffled and test is evaluated once with the best-validation checkpoint.

Actual dates from the included run:

| split | samples | first target date | last target date |
|---|---:|---|---|
| train | 2069 | 2015-03-03 | 2023-05-18 |
| val | 428 | 2023-06-20 | 2025-03-04 |
| test | 428 | 2025-04-02 | 2026-12-14 |

## Results (seed 42, CPU)

Daily log return on the test split (428 days):

| model | RMSE | MAE | IC (Pearson) | Direction Acc | R² |
|---|---:|---:|---:|---:|---:|
| LSTM | 0.01849 | 0.01228 | 0.1243 | 0.5000 | -0.0068 |
| zero forecast | 0.01845 | 0.01213 | — | — | — |
| train-mean forecast | 0.01842 | 0.01211 | — | — | — |

Reading the numbers honestly: the LSTM finds a modest positive correlation (IC ~0.12) but its point forecasts do not beat predicting zero / the training mean on RMSE-MAE, and direction accuracy is coin-flip. Daily returns are close to a martingale; this is the expected baseline behavior, and the value of the repo is the leakage-free harness that makes such a negative result visible.

## Notes and limitations

- Not investment advice; no transaction costs, slippage, or volatility scaling are modeled.
- Single asset, single seed; no hyperparameter search to avoid overfitting the test set.
- `adj_close` incorporates dividends and splits, so returns are total-return approximations.
- If you change `--lookback`, the embargo changes with it automatically.