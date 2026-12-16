# lstm-stock-return-forecast

Industrial-grade strict time-split LSTM for next-day stock return forecasting, written in PyTorch and demonstrated on AAPL daily data (2015-01-02 ~ 2026-12-14, 3005 trading days).

The point of this repo is **evaluation discipline**, not a profitable strategy: every step is causal, splits are chronological, the purge gap is explicit, scaling is fit on train only, training is reproducible, and the LSTM is benchmarked against naive baselines on a test set it never saw.

## Quick start

```bash
pip install -r requirements.txt
python lstm_return_forecast.py                 # tries yfinance, falls back to data/aapl_daily.csv
python lstm_return_forecast.py --csv data/aapl_daily.csv
python lstm_return_forecast.py --no-download   # offline, bundled CSV only
python -m pytest -q                            # 13 unit / integration tests
```

Outputs go to `results/`: `metrics.json`, `predictions_test.csv`, `train_history.csv`, `best_model.pt`.

## Data

- Source: Yahoo Finance chart API (`query1.finance.yahoo.com/v8/finance/chart/AAPL`), daily bars, `adj_close` used for returns.
- Bundled file: `data/aapl_daily.csv` (columns `date, open, high, low, close, adj_close, volume`).
- Live download path uses `yfinance`; optional dependency. On failure / rate-limit / empty payload the script logs a warning and falls back to the bundled CSV.
- Daily log return: `r_t = ln(adj_close_t / adj_close_{t-1})`.

## Model and causal features

For target day `k` (predicting `r_k`), the LSTM receives the last `L = 20` trading days of 4 causal features:

| feature | definition (known at close of day t) |
|---|---|
| `ret` | `r_t` |
| `vol_5` | 5-day rolling std of `r` |
| `mom_20` | 20-day rolling sum of `r` |
| `vol_ratio` | `volume_t / MA20(volume) - 1`, clipped to [-5, 5] |

Architecture: 2-layer LSTM (hidden 32, dropout 0.1) -> LayerNorm -> Linear(32, 1). Target and inputs are standardized with training-split statistics only; standardized inputs clipped to ±10 (`--clip-z 0` disables). MSE loss; AdamW (lr 1e-3, weight decay 1e-4); gradient clipping 1.0; ReduceLROnPlateau on validation loss; early stopping on validation loss (patience 12); best-validation checkpoint restored before the single test evaluation.

## Strict time split

Split is by **target-day index** on the feature frame, never random:

- `i1 = floor(train_frac * N)`, `i2 = floor((train_frac + val_frac) * N)`
- train: `k in [L, i1)`
- **purge / embargo**: `embargo` (default `L = 20`) target days dropped at each boundary, so no window and no label can straddle two splits
- val: `k in [i1 + embargo, i2)`
- test: `k in [i2 + embargo, N)`

After split construction the code asserts: dates are strictly increasing within each split, date ranges don't overlap across splits, and no target date appears in two splits. Training DataLoader shuffles samples *within* the train split only (seeded generator); val/test order is never shuffled.

Actual dates from the included run:

| split | samples | first target date | last target date |
|---|---:|---|---|
| train | 2069 | 2015-03-03 | 2023-05-18 |
| val | 428 | 2023-06-20 | 2025-03-04 |
| test | 428 | 2025-04-02 | 2026-12-14 |

## Corner cases handled

| Area | Handling |
|---|---|
| Input CSV / download | missing file, unreadable CSV, empty download, MultiIndex yfinance columns, `Close` fallback when `adj_close` absent, missing `volume` degrades to constant volume |
| Dirty rows | invalid dates, non-numeric / non-positive prices dropped with counts logged; negative volume clipped to 0; duplicate dates keep last; unsorted rows sorted; timezone normalized |
| Feature edge cases | inf from zero rolling mean guarded, `vol_ratio` clipped and NaN-filled, feature frame checked for NaN/inf before splitting |
| Split configuration | invalid lookback / embargo / fractions / min-samples rejected with clear `DataValidationError`; insufficient data reports required vs available rows; split overlap invariant asserted |
| Scaling | zero/near-zero std guarded; all statistics fit on train only; optional z-score clipping |
| Model | invalid hidden/layers/dropout rejected; dropout applied only for multi-layer LSTM |
| Training | non-finite loss breaks cleanly instead of poisoning weights; no finite checkpoint raises; best state restored; model selection uses val only |
| Evaluation | empty / mismatched / non-finite metric inputs rejected; constant predictions give IC = 0; all-zero true values give NaN direction accuracy; NaN/Inf serialized safely in JSON |
| Device / reproducibility | `--device auto|cpu|cuda|mps` with availability checks; seeded Python/NumPy/PyTorch/DataLoader; `--deterministic` for deterministic kernels |
| CLI / artifacts | invalid arguments exit code 2 with logged reason; atomic writes (`.tmp` + `os.replace`); timestamped-safe outputs; checkpoint embeds scaler, config, feature schema |
| CI | byte-compile + unit tests + 3-epoch smoke run on bundled CSV |

## Results (seed 42, CPU)

Daily log return on the test split (428 days):

| model | RMSE | MAE | IC (Pearson) | Direction Acc | R² |
|---|---:|---:|---:|---:|---:|
| LSTM | 0.01867 | 0.01239 | 0.0634 | 0.5070 | -0.0266 |
| zero forecast | 0.01845 | 0.01213 | — | — | — |
| train-mean forecast | 0.01842 | 0.01211 | — | — | — |
| persistence forecast | 0.02567 | 0.01711 | — | — | — |

Reading the numbers honestly: the LSTM finds a weak positive correlation (IC ~0.06) and its point forecasts do not beat predicting zero / the training mean on RMSE-MAE (MSE skill vs zero = -2.4%). Daily returns are close to a martingale; this is the expected baseline behavior, and the value of the repo is the leakage-free harness that makes such a negative result visible.

## Notes and limitations

- Not investment advice; no transaction costs, slippage, or volatility scaling are modeled.
- Single asset, single seed; no hyperparameter search to avoid overfitting the test set.
- `adj_close` incorporates dividends and splits, so returns are total-return approximations.
- If you change `--lookback`, the embargo changes with it automatically unless `--embargo` is set explicitly.