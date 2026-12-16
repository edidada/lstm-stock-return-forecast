#!/usr/bin/env python3
"""Strict time-split LSTM for next-day stock return forecasting.

Data flow (all causal, no look-ahead):
  adjusted close -> daily log returns r_t = ln(P_t / P_{t-1})
  features at day t -> [r_t, 5d realized vol, 20d momentum, volume ratio]
  sample k      -> X = features[k-L : k], y = r_k   (predicts return of day k)

Split (chronological, never shuffled across boundaries):
  train : target-day index k in [L, i1]
  purge : embargo = L trading days dropped between train/val and val/test
  val   : k in [i1 + L, i2]
  test  : k in [i2 + L, n-1]
  i1 = floor(0.70 * n_returns), i2 = floor(0.85 * n_returns), n_returns = len(returns)

Scaling statistics (mean/std per channel) and target stats are fit on the
training split only. The test split is evaluated once with the checkpoint that
had the best validation loss. Baselines: zero forecast, train-mean forecast.

Usage:
  python lstm_return_forecast.py                       # download AAPL via yfinance, fallback to data/aapl_daily.csv
  python lstm_return_forecast.py --csv data/aapl_daily.csv
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------- data
def load_prices(csv_path: str | None, ticker: str) -> pd.DataFrame:
    """Load OHLCV data. Prefer explicit CSV, otherwise try yfinance and fall back to bundled CSV."""
    if csv_path:
        df = pd.read_csv(csv_path)
    else:
        df = pd.DataFrame()
        try:
            import yfinance as yf  # optional dependency

            raw = yf.download(ticker, start="2015-01-01", auto_adjust=True, progress=False, threads=False)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            if len(raw) > 0:
                raw = raw.reset_index()
                df = pd.DataFrame(
                    {
                        "date": pd.to_datetime(raw["Date"]).dt.strftime("%Y-%m-%d"),
                        "adj_close": raw["Close"].astype(float),
                        "volume": raw["Volume"].astype(float),
                    }
                )
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] yfinance download failed: {exc}")
        if df.empty:
            fallback = ROOT / "data" / "aapl_daily.csv"
            print(f"[info] falling back to bundled dataset: {fallback}")
            df = pd.read_csv(fallback)

    df["date"] = pd.to_datetime(df["date"])
    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"]
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return df[["date", "adj_close", "volume"]]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Causal features computed with information available at the close of day t."""
    out = pd.DataFrame({"date": df["date"]})
    price = df["adj_close"].astype(float)
    ret = np.log(price / price.shift(1))
    out["ret"] = ret
    out["vol_5"] = ret.rolling(5).std()
    out["mom_20"] = ret.rolling(20).sum()
    vol_ma20 = df["volume"].astype(float).rolling(20).mean()
    out["vol_ratio"] = df["volume"].astype(float) / vol_ma20 - 1.0
    return out


@dataclass
class Split:
    name: str
    start_date: str
    end_date: str
    x: np.ndarray  # (N, L, F)
    y: np.ndarray  # (N,)


def make_splits(feat: pd.DataFrame, lookback: int, embargo: int):
    """Build strictly chronological train/val/test windows with a purge gap."""
    data = feat.dropna().reset_index(drop=True)
    n = len(data)
    i1 = int(0.70 * n)
    i2 = int(0.85 * n)
    feats = data[["ret", "vol_5", "mom_20", "vol_ratio"]].to_numpy(dtype=np.float32)

    def windows(k_lo: int, k_hi: int, name: str) -> Split:
        xs, ys, ends = [], [], []
        for k in range(max(k_lo, lookback), k_hi):
            xs.append(feats[k - lookback : k])
            ys.append(feats[k, 0])  # target = log return on day k
            ends.append(k)
        x = np.stack(xs).astype(np.float32)
        y = np.asarray(ys, dtype=np.float32)
        return Split(name, data["date"].iloc[ends[0]].strftime("%Y-%m-%d"),
                     data["date"].iloc[ends[-1]].strftime("%Y-%m-%d"), x, y)

    train = windows(lookback, i1, "train")
    val = windows(i1 + embargo, i2, "val")  # embargo trading days dropped
    test = windows(i2 + embargo, n, "test")
    meta = {
        "returns_rows": n,
        "window_start": data["date"].iloc[0].strftime("%Y-%m-%d"),
        "window_end": data["date"].iloc[-1].strftime("%Y-%m-%d"),
        "train_cutoff": data["date"].iloc[i1 - 1].strftime("%Y-%m-%d"),
        "val_cutoff": data["date"].iloc[i2 - 1].strftime("%Y-%m-%d"),
        "purged_train_val": (data["date"].iloc[i1].strftime("%Y-%m-%d"), data["date"].iloc[i1 + embargo - 1].strftime("%Y-%m-%d"))
        if i1 + embargo - 1 < n else None,
        "purged_val_test": (data["date"].iloc[i2].strftime("%Y-%m-%d"), data["date"].iloc[i2 + embargo - 1].strftime("%Y-%m-%d"))
        if i2 + embargo - 1 < n else None,
        "lookback": lookback,
        "embargo": embargo,
    }
    return train, val, test, meta


# ----------------------------------------------------------------------------- model
class ReturnLSTM(nn.Module):
    def __init__(self, n_features: int, hidden: int = 32, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


# ----------------------------------------------------------------------------- metrics
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    ic = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    nonzero = y_true != 0
    hit = float(np.mean(np.sign(y_true[nonzero]) == np.sign(y_pred[nonzero]))) if nonzero.any() else float("nan")
    return {"rmse": rmse, "mae": mae, "r2": float(r2), "ic": ic, "direction_accuracy": hit, "n": int(len(y_true))}


def main():
    ap = argparse.ArgumentParser(description="Strict time-split LSTM return forecaster")
    ap.add_argument("--csv", default=None, help="CSV with date,adj_close[,volume]; default: yfinance then bundled CSV")
    ap.add_argument("--ticker", default="AAPL")
    ap.add_argument("--lookback", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    args = ap.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))

    df = load_prices(args.csv, args.ticker)
    feat = build_features(df)
    train, val, test, meta = make_splits(feat, args.lookback, embargo=args.lookback)
    print(f"data={len(df)} rows | train={len(train.y)} val={len(val.y)} test={len(test.y)} "
          f"| train {train.start_date}~{train.end_date} | val {val.start_date}~{val.end_date} "
          f"| test {test.start_date}~{test.end_date}")

    # Standardize features and targets using TRAIN statistics only.
    x_mean = train.x.reshape(-1, train.x.shape[-1]).mean(axis=0)
    x_std = train.x.reshape(-1, train.x.shape[-1]).std(axis=0) + 1e-8
    y_mean = float(train.y.mean())
    y_std = float(train.y.std()) + 1e-8

    def norm_x(x):
        return (x - x_mean) / x_std

    def norm_y(y):
        return (y - y_mean) / y_std

    tx = torch.from_numpy(norm_x(train.x))
    ty = torch.from_numpy(norm_y(train.y))
    vx = torch.from_numpy(norm_x(val.x))
    vy = torch.from_numpy(norm_y(val.y))
    sx = torch.from_numpy(norm_x(test.x))

    train_loader = DataLoader(TensorDataset(tx, ty), batch_size=args.batch_size, shuffle=True)
    model = ReturnLSTM(train.x.shape[-1], hidden=args.hidden, layers=args.layers)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    bad = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= len(train.y)

        model.eval()
        with torch.no_grad():
            v_loss = float(loss_fn(model(vx), vy).item())
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": v_loss})
        if v_loss < best_val - 1e-6:
            best_val = v_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {epoch}, best epoch {best_epoch}")
                break
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch:03d} train_mse={tr_loss:.4f} val_mse={v_loss:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_pred = model(vx).numpy() * y_std + y_mean
        test_pred = model(sx).numpy() * y_std + y_mean

    # Baselines computed without ever peeking at future/test data.
    baselines = {
        "zero_forecast": np.zeros_like(test.y),
        "train_mean_forecast": np.full_like(test.y, y_mean),
    }
    results = {
        "config": {k: v for k, v in vars(args).items() if k not in ("out_dir",)},
        "split": meta,
        "data_rows": len(df),
        "best_epoch": best_epoch,
        "val": compute_metrics(val.y, val_pred),
        "test": compute_metrics(test.y, test_pred),
        "baselines_test": {name: compute_metrics(test.y, p) for name, p in baselines.items()},
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame({"y_true": test.y, "y_pred": test_pred, "y_naive_zero": baselines["zero_forecast"]}).to_csv(
        out_dir / "predictions_test.csv", index=False
    )
    pd.DataFrame(history).to_csv(out_dir / "train_history.csv", index=False)

    print("\n=== Test metrics (daily log return) ===")
    print(f"LSTM      RMSE={results['test']['rmse']:.5f} MAE={results['test']['mae']:.5f} "
          f"IC={results['test']['ic']:.4f} DirAcc={results['test']['direction_accuracy']:.4f} R2={results['test']['r2']:.4f}")
    for name, m in results["baselines_test"].items():
        print(f"{name:22s} RMSE={m['rmse']:.5f} MAE={m['mae']:.5f}")
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()