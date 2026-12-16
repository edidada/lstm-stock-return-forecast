#!/usr/bin/env python3
"""Industrial-grade strict time-split LSTM for next-day stock return forecasting.

Design goals:
  - Strict chronological evaluation: no look-ahead in features, scaling, splits, or model selection.
  - Explicit purge/embargo gap between splits and a hard check that date ranges never overlap.
  - Defensive data ingestion: schema normalization, dirty-row handling, deduplication, fallback dataset.
  - Reproducible training: seeded Python/NumPy/PyTorch/DataLoader, optional deterministic kernels.
  - Robust training loop: gradient clipping, LR scheduling, non-finite loss guards, early stopping,
    best-checkpoint restoration, and a single final evaluation on the untouched test split.
  - Atomic artifact writes: metrics.json, train_history.csv, predictions_test.csv, best_model.pt.

Data flow (all causal, no look-ahead):
  adjusted close -> daily log returns r_t = ln(P_t / P_{t-1})
  features at day t -> [r_t, 5d realized vol, 20d momentum, volume ratio]
  sample k      -> X = features[k-L : k], y = r_k   (predicts return of day k)

Split (chronological, never shuffled across boundaries):
  i1 = floor(train_frac * N), i2 = floor((train_frac + val_frac) * N), N = usable feature rows
  train : target-day k in [L, i1)
  purge : embargo (default L) target days dropped at each boundary
  val   : k in [i1 + embargo, i2)
  test  : k in [i2 + embargo, N)

Scaling statistics (mean/std per channel) and target stats are fit on the
training split only. Baselines: zero forecast, train-mean forecast, persistence.

Usage:
  python lstm_return_forecast.py
  python lstm_return_forecast.py --csv data/aapl_daily.csv --device auto
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger("lstm_return_forecast")

FEATURE_COLUMNS: tuple[str, ...] = ("ret", "vol_5", "mom_20", "vol_ratio")
EPS = 1e-8


class DataValidationError(ValueError):
    """Raised when input data or split configuration is invalid."""


# ----------------------------------------------------------------------------- utilities
def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_df(path: Path, df: pd.DataFrame) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _fmt_date(value: Any) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d")


# ----------------------------------------------------------------------------- data
def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
    return out


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise DataValidationError(f"CSV not found: {path}")
    try:
        return pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        raise DataValidationError(f"failed to read CSV {path}: {exc}") from exc


def _download_with_yfinance(ticker: str, start: str) -> pd.DataFrame:
    try:
        import yfinance as yf  # optional dependency
    except ImportError:
        LOGGER.warning("yfinance is not installed; skipping live download")
        return pd.DataFrame()
    try:
        raw = yf.download(ticker, start=start, auto_adjust=True, progress=False, threads=False)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("yfinance download failed for %s: %s", ticker, exc)
        return pd.DataFrame()
    if raw is None or len(raw) == 0:
        LOGGER.warning("yfinance returned no rows for %s", ticker)
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.reset_index()
    raw = _standardize_columns(raw)
    date_col = "date" if "date" in raw.columns else ("datetime" if "datetime" in raw.columns else None)
    if date_col is None or "close" not in raw.columns:
        LOGGER.warning("yfinance payload has unexpected columns: %s", list(raw.columns))
        return pd.DataFrame()
    out = pd.DataFrame({"date": raw[date_col], "adj_close": raw["close"]})
    out["volume"] = raw["volume"] if "volume" in raw.columns else np.nan
    return out


def load_prices(
    csv_path: str | None,
    ticker: str,
    allow_download: bool = True,
    start: str = "2015-01-01",
    fallback_path: Path | None = None,
) -> pd.DataFrame:
    """Load and sanitize daily prices into columns [date, adj_close, volume].

    Handles: explicit CSV, live yfinance with fallback to bundled CSV, missing/renamed
    columns, invalid dates/prices, duplicates, unsorted rows, negative/zero volume.
    """
    if csv_path:
        df = _load_csv(Path(csv_path))
        source = str(csv_path)
    else:
        df = _download_with_yfinance(ticker, start) if allow_download else pd.DataFrame()
        source = f"yfinance:{ticker}"
        if df.empty:
            bundled = fallback_path or (ROOT / "data" / "aapl_daily.csv")
            LOGGER.info("falling back to bundled dataset: %s", bundled)
            df = _load_csv(bundled)
            source = str(bundled)

    if df.empty:
        raise DataValidationError(f"no rows loaded from {source}")

    df = _standardize_columns(df)
    if "date" not in df.columns:
        raise DataValidationError(f"missing required column 'date' in {source}; columns={list(df.columns)}")
    if "adj_close" not in df.columns:
        if "close" in df.columns:
            df["adj_close"] = df["close"]
        else:
            raise DataValidationError(
                f"missing required price column ('adj_close' or 'close') in {source}; columns={list(df.columns)}"
            )

    if "volume" not in df.columns:
        LOGGER.warning("column 'volume' missing in %s; using constant volume (vol_ratio feature becomes 0)", source)
        df["volume"] = 1.0

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df["date"], errors="coerce")
    out["adj_close"] = pd.to_numeric(df["adj_close"], errors="coerce")
    out["volume"] = pd.to_numeric(df["volume"], errors="coerce")

    n0 = len(out)
    bad_date = out["date"].isna()
    bad_price = out["adj_close"].isna() | ~np.isfinite(out["adj_close"]) | (out["adj_close"] <= 0)
    bad = bad_date | bad_price
    if bad.any():
        LOGGER.warning("dropping %d invalid row(s) (bad date or non-positive price) from %s", int(bad.sum()), source)
        out = out.loc[~bad].copy()
    if out.empty:
        raise DataValidationError(f"no valid rows remain after cleaning {source}")

    # Volume: non-numeric/negative -> 0, missing -> 0 (still causal and harmless).
    out["volume"] = out["volume"].fillna(0.0).clip(lower=0.0)

    # Normalize timezone-naive dates at midnight to make dedup / sorting deterministic.
    if getattr(out["date"].dt, "tz", None) is not None:
        out["date"] = out["date"].dt.tz_convert("UTC").dt.tz_localize(None)
    out["date"] = out["date"].dt.normalize()

    dup = out["date"].duplicated(keep="last")
    if dup.any():
        LOGGER.warning("dropping %d duplicate date row(s) from %s (keeping last)", int(dup.sum()), source)
        out = out.loc[~dup].copy()

    out = out.sort_values("date").reset_index(drop=True)
    LOGGER.info("loaded %d/%d valid rows from %s (%s -> %s)", len(out), n0, source,
                _fmt_date(out["date"].iloc[0]), _fmt_date(out["date"].iloc[-1]))
    return out[["date", "adj_close", "volume"]]


def build_features(df: pd.DataFrame, vol_ratio_clip: float = 5.0) -> pd.DataFrame:
    """Causal features computed with information available at the close of day t."""
    if vol_ratio_clip <= 0:
        raise DataValidationError("vol_ratio_clip must be > 0")
    if df.empty:
        raise DataValidationError("cannot build features from empty dataframe")
    out = pd.DataFrame({"date": df["date"]})
    price = df["adj_close"].astype(float)
    ret = np.log(price / price.shift(1)).replace([np.inf, -np.inf], np.nan)
    out["ret"] = ret
    out["vol_5"] = ret.rolling(5, min_periods=5).std()
    out["mom_20"] = ret.rolling(20, min_periods=20).sum()
    volume = df["volume"].astype(float)
    vol_ma20 = volume.rolling(20, min_periods=20).mean()
    safe_ma = vol_ma20.where(vol_ma20 > 0)
    out["vol_ratio"] = (volume / safe_ma - 1.0).replace([np.inf, -np.inf], np.nan)
    out["vol_ratio"] = out["vol_ratio"].clip(-vol_ratio_clip, vol_ratio_clip).fillna(0.0)
    return out


@dataclass
class Split:
    name: str
    start_date: str
    end_date: str
    dates: np.ndarray  # (N,) ISO date strings of target days
    x: np.ndarray  # (N, L, F)
    y: np.ndarray  # (N,)


def _validate_split_config(lookback: int, embargo: int, train_frac: float, val_frac: float,
                           min_samples: int) -> None:
    if lookback < 2:
        raise DataValidationError("lookback must be >= 2")
    if embargo < 0:
        raise DataValidationError("embargo must be >= 0")
    if not (0.0 < train_frac < 1.0):
        raise DataValidationError("train_frac must be in (0, 1)")
    if not (0.0 < val_frac < 1.0):
        raise DataValidationError("val_frac must be in (0, 1)")
    if train_frac + val_frac >= 1.0:
        raise DataValidationError("train_frac + val_frac must be < 1")
    if min_samples < 1:
        raise DataValidationError("min_samples must be >= 1")


def make_splits(
    feat: pd.DataFrame,
    lookback: int,
    embargo: int | None = None,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    min_samples: int = 20,
) -> tuple[Split, Split, Split, dict[str, Any]]:
    """Build strictly chronological train/val/test windows with a purge gap."""
    embargo = lookback if embargo is None else embargo
    _validate_split_config(lookback, embargo, train_frac, val_frac, min_samples)

    missing = [c for c in ("date", *FEATURE_COLUMNS) if c not in feat.columns]
    if missing:
        raise DataValidationError(f"feature frame missing columns: {missing}")

    data = feat.dropna(subset=list(FEATURE_COLUMNS)).reset_index(drop=True)
    values = data[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    if len(data) == 0:
        raise DataValidationError("no valid feature rows after dropping NaN")
    if not np.isfinite(values).all():
        raise DataValidationError("feature frame contains NaN or inf after cleaning")

    n = len(data)
    i1 = int(train_frac * n)
    i2 = int((train_frac + val_frac) * n)

    # Need: train window(s), purge, val, purge, test.
    if i1 <= lookback or i2 <= i1 + embargo or n <= i2 + embargo:
        raise DataValidationError(
            f"insufficient data for split: usable_rows={n}, lookback={lookback}, embargo={embargo}, "
            f"i1={i1}, i2={i2}; need at least {lookback + 2 * embargo + 3 * min_samples} rows"
        )

    feats32 = values.astype(np.float32)
    window_view = np.lib.stride_tricks.sliding_window_view(feats32, lookback, axis=0)  # (n-L+1, F, L)
    all_x = np.transpose(window_view, (0, 2, 1))  # (n-L+1, L, F)
    dates_iso = pd.to_datetime(data["date"]).dt.strftime("%Y-%m-%d").to_numpy()

    def windows(k_lo: int, k_hi: int, name: str) -> Split:
        k_lo = max(k_lo, lookback)
        if k_hi <= k_lo:
            raise DataValidationError(f"{name} split is empty: k range [{k_lo}, {k_hi})")
        x = np.ascontiguousarray(all_x[k_lo - lookback : k_hi - lookback])
        y = feats32[k_lo:k_hi, 0].astype(np.float32)
        dates = dates_iso[k_lo:k_hi]
        if len(y) < min_samples:
            raise DataValidationError(f"{name} split has only {len(y)} samples (< min_samples={min_samples})")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise DataValidationError(f"{name} split contains non-finite values")
        return Split(name, str(dates[0]), str(dates[-1]), dates, x, y)

    train = windows(lookback, i1, "train")
    val = windows(i1 + embargo, i2, "val")
    test = windows(i2 + embargo, n, "test")

    meta: dict[str, Any] = {
        "usable_rows": n,
        "window_start": _fmt_date(data["date"].iloc[0]),
        "window_end": _fmt_date(data["date"].iloc[-1]),
        "lookback": lookback,
        "embargo": embargo,
        "train_frac": train_frac,
        "val_frac": val_frac,
        "test_frac": round(1.0 - train_frac - val_frac, 10),
        "train_samples": len(train.y),
        "val_samples": len(val.y),
        "test_samples": len(test.y),
        "train_cutoff": train.end_date,
        "val_cutoff": val.end_date,
        "purged_train_val": (
            _fmt_date(data["date"].iloc[i1]),
            _fmt_date(data["date"].iloc[i1 + embargo - 1]),
        )
        if i1 + embargo - 1 < n
        else None,
        "purged_val_test": (
            _fmt_date(data["date"].iloc[i2]),
            _fmt_date(data["date"].iloc[i2 + embargo - 1]),
        )
        if i2 + embargo - 1 < n
        else None,
    }
    _assert_no_overlap(train, val, test)
    return train, val, test, meta


def _assert_no_overlap(train: Split, val: Split, test: Split) -> None:
    for prev, nxt in ((train, val), (val, test)):
        if not (prev.end_date < nxt.start_date):
            raise AssertionError(f"split overlap detected: {prev.name} ends {prev.end_date}, {nxt.name} starts {nxt.start_date}")
        if len(np.intersect1d(prev.dates, nxt.dates)) > 0:
            raise AssertionError(f"date overlap detected between {prev.name} and {nxt.name}")
    for split in (train, val, test):
        if not np.all(split.dates[:-1] < split.dates[1:]):
            raise AssertionError(f"{split.name} dates are not strictly increasing")
        if split.x.ndim != 3 or split.x.shape[0] != len(split.y) or split.x.shape[2] != len(FEATURE_COLUMNS):
            raise AssertionError(f"{split.name} tensor shape mismatch: x={split.x.shape}, y={split.y.shape}")


# ----------------------------------------------------------------------------- scaling
@dataclass
class Scaler:
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: float
    y_std: float

    @classmethod
    def fit(cls, x_train: np.ndarray, y_train: np.ndarray) -> "Scaler":
        if len(y_train) == 0:
            raise DataValidationError("cannot fit scaler on empty training split")
        flat = x_train.reshape(-1, x_train.shape[-1])
        x_mean = flat.mean(axis=0)
        x_std = flat.std(axis=0)
        x_std = np.where(x_std < 1e-8, 1.0, x_std)
        y_mean = float(y_train.mean())
        y_std = float(y_train.std())
        if y_std < 1e-8:
            y_std = 1.0
        return cls(x_mean=x_mean.astype(np.float32), x_std=x_std.astype(np.float32), y_mean=y_mean, y_std=y_std)

    def transform_x(self, x: np.ndarray, clip_z: float | None = None) -> np.ndarray:
        out = (x - self.x_mean) / self.x_std
        if clip_z is not None and clip_z > 0:
            out = np.clip(out, -clip_z, clip_z)
        return out.astype(np.float32)

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        return ((y - self.y_mean) / self.y_std).astype(np.float32)

    def inverse_y(self, y: np.ndarray) -> np.ndarray:
        return (y * self.y_std + self.y_mean).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "x_mean": self.x_mean.tolist(),
            "x_std": self.x_std.tolist(),
            "y_mean": self.y_mean,
            "y_std": self.y_std,
        }


# ----------------------------------------------------------------------------- model
class ReturnLSTM(nn.Module):
    def __init__(self, n_features: int, hidden: int = 32, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        if hidden < 1:
            raise ValueError("hidden must be >= 1")
        if layers < 1:
            raise ValueError("layers must be >= 1")
        if not (0.0 <= dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        self.lstm = nn.LSTM(
            n_features, hidden, num_layers=layers, batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def resolve_device(requested: str) -> torch.device:
    req = requested.strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(req)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise DataValidationError("device=cuda requested but CUDA is not available")
    if device.type == "mps" and not (getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()):
        raise DataValidationError("device=mps requested but MPS is not available")
    return device


@torch.no_grad()
def predict_tensor(model: nn.Module, x: torch.Tensor, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    for start in range(0, len(x), batch_size):
        xb = x[start : start + batch_size].to(device, non_blocking=True)
        preds.append(model(xb).detach().cpu().numpy())
    if not preds:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(preds)


# ----------------------------------------------------------------------------- metrics
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if y_true.size == 0 or y_pred.size == 0:
        raise ValueError("cannot compute metrics on empty arrays")
    if y_true.size != y_pred.size:
        raise ValueError(f"length mismatch: y_true={y_true.size}, y_pred={y_pred.size}")
    if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
        raise ValueError("metrics received non-finite values")

    err = y_pred - y_true
    mse = float(np.mean(err ** 2))
    rmse = float(math.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else float("nan")
    if y_true.std() > 1e-12 and y_pred.std() > 1e-12:
        ic = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        ic = 0.0
    nonzero = y_true != 0
    if nonzero.any():
        direction = float(np.mean(np.sign(y_true[nonzero]) == np.sign(y_pred[nonzero])))
    else:
        direction = float("nan")
    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "ic": ic,
        "direction_accuracy": direction,
        "n": int(y_true.size),
    }


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return _json_safe(float(obj))
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


# ----------------------------------------------------------------------------- validation
def validate_args(args: argparse.Namespace) -> None:
    if args.lookback < 2:
        raise DataValidationError("--lookback must be >= 2")
    if args.embargo is not None and args.embargo < 0:
        raise DataValidationError("--embargo must be >= 0")
    if args.hidden < 1:
        raise DataValidationError("--hidden must be >= 1")
    if args.layers < 1:
        raise DataValidationError("--layers must be >= 1")
    if not (0.0 <= args.dropout < 1.0):
        raise DataValidationError("--dropout must be in [0, 1)")
    if args.epochs < 1:
        raise DataValidationError("--epochs must be >= 1")
    if args.batch_size < 1:
        raise DataValidationError("--batch-size must be >= 1")
    if not (args.lr > 0):
        raise DataValidationError("--lr must be > 0")
    if args.weight_decay < 0:
        raise DataValidationError("--weight-decay must be >= 0")
    if args.patience < 1:
        raise DataValidationError("--patience must be >= 1")
    if args.clip_z < 0:
        raise DataValidationError("--clip-z must be >= 0")
    if args.min_samples < 1:
        raise DataValidationError("--min-samples must be >= 1")
    _validate_split_config(args.lookback, args.lookback if args.embargo is None else args.embargo,
                           args.train_frac, args.val_frac, args.min_samples)


# ----------------------------------------------------------------------------- training
def train_and_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    seed = args.seed
    set_seed(seed, deterministic=args.deterministic)
    device = resolve_device(args.device)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    LOGGER.info("device=%s | torch=%s | seed=%d", device, torch.__version__, seed)

    df = load_prices(args.csv, args.ticker, allow_download=not args.no_download)
    feat = build_features(df, vol_ratio_clip=args.vol_ratio_clip)
    train, val, test, meta = make_splits(
        feat, args.lookback, embargo=args.embargo,
        train_frac=args.train_frac, val_frac=args.val_frac, min_samples=args.min_samples,
    )
    LOGGER.info(
        "splits | train=%d (%s~%s) | val=%d (%s~%s) | test=%d (%s~%s)",
        len(train.y), train.start_date, train.end_date,
        len(val.y), val.start_date, val.end_date,
        len(test.y), test.start_date, test.end_date,
    )

    # Fit scaling on training split ONLY.
    scaler = Scaler.fit(train.x, train.y)
    clip = args.clip_z if args.clip_z > 0 else None
    tx = torch.from_numpy(scaler.transform_x(train.x, clip))
    ty = torch.from_numpy(scaler.transform_y(train.y))
    vx = torch.from_numpy(scaler.transform_x(val.x, clip))
    vy = torch.from_numpy(scaler.transform_y(val.y))
    sx = torch.from_numpy(scaler.transform_x(test.x, clip))

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(tx, ty), batch_size=min(args.batch_size, len(tx)),
        shuffle=True, generator=generator, num_workers=0, drop_last=False,
    )

    model = ReturnLSTM(len(FEATURE_COLUMNS), hidden=args.hidden, layers=args.layers, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(2, args.patience // 4), min_lr=1e-6,
    )
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    bad_epochs = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        seen = 0
        aborted = False
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            if not torch.isfinite(loss):
                LOGGER.error("non-finite training loss at epoch %d; aborting epoch", epoch)
                aborted = True
                break
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(xb)
            seen += len(xb)
        if aborted or seen == 0:
            break
        train_loss = train_loss_sum / seen

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(vx.to(device)), vy.to(device)).item())
        if not math.isfinite(val_loss):
            LOGGER.error("non-finite validation loss at epoch %d; stopping training", epoch)
            break

        lr = float(optimizer.param_groups[0]["lr"])
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": lr})
        scheduler.step(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
        if epoch == 1 or epoch % 10 == 0:
            LOGGER.info("epoch %03d | train_mse=%.4f | val_mse=%.4f | lr=%.2e | best_epoch=%d",
                        epoch, train_loss, val_loss, lr, best_epoch)
        if bad_epochs >= args.patience:
            LOGGER.info("early stopping at epoch %d (best epoch %d)", epoch, best_epoch)
            break

    if best_state is None:
        raise RuntimeError("training produced no finite validation checkpoint")

    model.load_state_dict(best_state)
    model.eval()

    val_pred_scaled = predict_tensor(model, vx, device, args.batch_size)
    test_pred_scaled = predict_tensor(model, sx, device, args.batch_size)
    val_pred = scaler.inverse_y(val_pred_scaled)
    test_pred = scaler.inverse_y(test_pred_scaled)

    # Causal baselines: zero, training mean, and persistence (previous day's return).
    baselines = {
        "zero_forecast": np.zeros_like(test.y, dtype=np.float32),
        "train_mean_forecast": np.full_like(test.y, scaler.y_mean, dtype=np.float32),
        "persistence_forecast": test.x[:, -1, 0].astype(np.float32),
    }
    test_metrics = compute_metrics(test.y, test_pred)
    baselines_test = {name: compute_metrics(test.y, pred) for name, pred in baselines.items()}
    mse_zero = float(baselines_test["zero_forecast"]["mse"])
    skill_vs_zero = 1.0 - float(test_metrics["mse"]) / mse_zero if mse_zero > 0 else float("nan")

    results: dict[str, Any] = {
        "config": {k: v for k, v in vars(args).items() if k != "out_dir"},
        "device": str(device),
        "feature_columns": list(FEATURE_COLUMNS),
        "scaler": scaler.to_dict(),
        "split": meta,
        "data_rows": int(len(df)),
        "best_epoch": best_epoch,
        "best_val_mse_scaled": best_val,
        "val": compute_metrics(val.y, val_pred),
        "test": test_metrics,
        "baselines_test": baselines_test,
        "mse_skill_vs_zero": skill_vs_zero,
        "packages": {"torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(out_dir / "metrics.json", json.dumps(_json_safe(results), indent=2, ensure_ascii=False) + "\n")
    _atomic_write_df(
        out_dir / "predictions_test.csv",
        pd.DataFrame({
            "date": test.dates,
            "y_true": test.y.astype(np.float64),
            "y_pred": test_pred.astype(np.float64),
            "y_zero": baselines["zero_forecast"].astype(np.float64),
            "y_train_mean": baselines["train_mean_forecast"].astype(np.float64),
            "y_persistence": baselines["persistence_forecast"].astype(np.float64),
        }),
    )
    _atomic_write_df(out_dir / "train_history.csv", pd.DataFrame(history))
    torch.save(
        {
            "state_dict": best_state,
            "config": {k: v for k, v in vars(args).items() if k != "out_dir"},
            "feature_columns": list(FEATURE_COLUMNS),
            "scaler": scaler.to_dict(),
            "best_epoch": best_epoch,
            "best_val_mse_scaled": best_val,
        },
        out_dir / "best_model.pt",
    )

    LOGGER.info(
        "test | RMSE=%.5f MAE=%.5f IC=%.4f DirAcc=%.4f R2=%.4f | skill_vs_zero=%.4f",
        test_metrics["rmse"], test_metrics["mae"], test_metrics["ic"],
        test_metrics["direction_accuracy"], test_metrics["r2"], skill_vs_zero,
    )
    for name, m in baselines_test.items():
        LOGGER.info("baseline %-22s | RMSE=%.5f MAE=%.5f", name, m["rmse"], m["mae"])
    LOGGER.info("artifacts written to %s", out_dir)
    return results


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Strict time-split LSTM return forecaster")
    ap.add_argument("--csv", default=None, help="CSV with date,adj_close[,volume]; default: yfinance then bundled CSV")
    ap.add_argument("--ticker", default="AAPL")
    ap.add_argument("--no-download", action="store_true", help="skip yfinance and use bundled CSV when --csv is absent")
    ap.add_argument("--lookback", type=int, default=20)
    ap.add_argument("--embargo", type=int, default=None, help="purged trading days per boundary (default: lookback)")
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--min-samples", type=int, default=20, help="minimum samples required per split")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--deterministic", action="store_true", help="prefer deterministic torch kernels")
    ap.add_argument("--clip-z", type=float, default=10.0, help="clip standardized inputs to [-clip_z, clip_z]; 0 disables")
    ap.add_argument("--vol-ratio-clip", type=float, default=5.0, help="clip raw volume-ratio feature to +/- this value")
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    try:
        train_and_evaluate(args)
    except DataValidationError as exc:
        LOGGER.error("validation error: %s", exc)
        return 2
    except FileNotFoundError as exc:
        LOGGER.error("file error: %s", exc)
        return 2
    except Exception:  # noqa: BLE001
        LOGGER.exception("unexpected failure")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())