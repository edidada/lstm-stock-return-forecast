import json

import numpy as np
import pandas as pd
import pytest
import torch

import lstm_return_forecast as lrf


def make_prices(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    rets = rng.normal(0.0003, 0.015, size=n)
    price = 100.0 * np.exp(np.cumsum(rets))
    volume = rng.integers(1_000_000, 5_000_000, size=n).astype(float)
    return pd.DataFrame({"date": dates, "adj_close": price, "volume": volume})


# ----------------------------------------------------------------------------- ingestion
def test_load_prices_cleans_dirty_rows(tmp_path):
    csv = tmp_path / "dirty.csv"
    csv.write_text(
        "Date,Close,Volume\n"
        "2020-01-03,101,1000\n"
        "2020-01-02,100,1000\n"
        "2020-01-02,100.5,1200\n"     # duplicate date -> keep last
        "not-a-date,99,1000\n"        # bad date -> dropped
        "2020-01-06,-5,1000\n"        # negative price -> dropped
        "2020-01-07,abc,1000\n"       # non-numeric price -> dropped
        "2020-01-08,102,-3\n",        # negative volume -> clipped to 0
        encoding="utf-8",
    )
    df = lrf.load_prices(str(csv), ticker="X")
    assert list(df.columns) == ["date", "adj_close", "volume"]
    assert len(df) == 3
    assert df["date"].is_monotonic_increasing
    assert df.loc[df["date"] == pd.Timestamp("2020-01-02"), "adj_close"].iloc[0] == 100.5
    assert (df["volume"] >= 0).all()
    assert df.loc[df["date"] == pd.Timestamp("2020-01-08"), "volume"].iloc[0] == 0.0


def test_load_prices_missing_file_and_columns(tmp_path):
    with pytest.raises(lrf.DataValidationError):
        lrf.load_prices(str(tmp_path / "nope.csv"), ticker="X")
    bad = tmp_path / "bad.csv"
    bad.write_text("date\n2020-01-01\n", encoding="utf-8")
    with pytest.raises(lrf.DataValidationError, match="price column"):
        lrf.load_prices(str(bad), ticker="X")


def test_load_prices_missing_volume_is_optional(tmp_path):
    csv = tmp_path / "novol.csv"
    csv.write_text("date,adj_close\n2020-01-02,10\n2020-01-03,11\n", encoding="utf-8")
    df = lrf.load_prices(str(csv), ticker="X")
    assert len(df) == 2
    assert (df["volume"] == 1.0).all()


# ----------------------------------------------------------------------------- features
def test_features_are_causal():
    df = make_prices(120)
    f1 = lrf.build_features(df)
    shocked = df.copy()
    shocked.loc[100:, "adj_close"] *= 3.0
    f2 = lrf.build_features(shocked)
    # Rows strictly before the shock must be identical.
    pd.testing.assert_frame_equal(f1.iloc[:100].reset_index(drop=True), f2.iloc[:100].reset_index(drop=True))


# ----------------------------------------------------------------------------- splits
def _splits(lookback=10, embargo=10):
    df = make_prices(400)
    feat = lrf.build_features(df)
    return df, feat, lrf.make_splits(feat, lookback=lookback, embargo=embargo, min_samples=10)


def test_splits_are_strictly_chronological_with_purge():
    _, feat, (train, val, test, meta) = _splits()
    assert train.end_date < val.start_date < val.end_date < test.start_date
    assert len(np.intersect1d(train.dates, val.dates)) == 0
    assert len(np.intersect1d(val.dates, test.dates)) == 0
    for s in (train, val, test):
        assert np.all(s.dates[:-1] < s.dates[1:])
        assert s.x.shape[0] == len(s.y) == len(s.dates)
        assert s.x.shape[2] == len(lrf.FEATURE_COLUMNS)
    # Purge gap in target days must equal embargo for each boundary.
    data = feat.dropna(subset=list(lrf.FEATURE_COLUMNS)).reset_index(drop=True)
    dates = data["date"].dt.strftime("%Y-%m-%d").tolist()
    gap1 = dates.index(val.start_date) - dates.index(train.end_date) - 1
    gap2 = dates.index(test.start_date) - dates.index(val.end_date) - 1
    assert gap1 == 10 and gap2 == 10
    assert meta["train_samples"] == len(train.y)


def test_split_targets_match_feature_rows():
    _, feat, (train, val, test, _) = _splits(lookback=10, embargo=10)
    data = feat.dropna(subset=list(lrf.FEATURE_COLUMNS)).reset_index(drop=True)
    ret_by_date = dict(zip(data["date"].dt.strftime("%Y-%m-%d"), data["ret"].astype(np.float32)))
    for s in (train, val, test):
        expected = np.array([ret_by_date[d] for d in s.dates], dtype=np.float32)
        np.testing.assert_allclose(s.y, expected, rtol=1e-6, atol=1e-7)
        # Last timestep of each window is the previous day's feature, never the target day.
        last_prev = np.array([data.loc[data["date"].dt.strftime("%Y-%m-%d") == d, "date"].index[0] - 1 for d in s.dates])
        prev_rets = data["ret"].to_numpy(dtype=np.float32)[last_prev]
        np.testing.assert_allclose(s.x[:, -1, 0], prev_rets, rtol=1e-6, atol=1e-7)


def test_split_insufficient_and_invalid_config():
    small = lrf.build_features(make_prices(60))
    with pytest.raises(lrf.DataValidationError):
        lrf.make_splits(small, lookback=20, embargo=20, min_samples=20)
    good = lrf.build_features(make_prices(400))
    with pytest.raises(lrf.DataValidationError):
        lrf.make_splits(good, lookback=10, embargo=10, train_frac=0.8, val_frac=0.3)
    with pytest.raises(lrf.DataValidationError):
        lrf.make_splits(good, lookback=1, embargo=10)


# ----------------------------------------------------------------------------- scaling & metrics
def test_scaler_fits_train_only():
    x_train = np.random.default_rng(0).normal(1.0, 2.0, size=(100, 5, 2)).astype(np.float32)
    y_train = np.random.default_rng(1).normal(0.01, 0.02, size=(100,)).astype(np.float32)
    scaler = lrf.Scaler.fit(x_train, y_train)
    np.testing.assert_allclose(scaler.x_mean, x_train.reshape(-1, 2).mean(axis=0), rtol=1e-5)
    x_test = np.full((10, 5, 2), 1e6, dtype=np.float32)
    transformed = scaler.transform_x(x_test, clip_z=10.0)
    assert transformed.max() <= 10.0 and transformed.min() >= -10.0
    # constant input channels must not blow up
    const_x = np.ones((30, 4, 2), dtype=np.float32)
    assert np.isfinite(lrf.Scaler.fit(const_x, np.zeros(30, dtype=np.float32)).transform_x(const_x)).all()


def test_metrics_edge_cases():
    y = np.array([0.01, -0.02, 0.03], dtype=np.float64)
    perfect = lrf.compute_metrics(y, y)
    assert perfect["rmse"] == pytest.approx(0.0)
    assert perfect["r2"] == pytest.approx(1.0)
    assert perfect["direction_accuracy"] == pytest.approx(1.0)
    const = lrf.compute_metrics(y, np.zeros_like(y))
    assert const["ic"] == 0.0
    zeros = lrf.compute_metrics(np.zeros(5), np.ones(5))
    assert np.isnan(zeros["direction_accuracy"])
    with pytest.raises(ValueError):
        lrf.compute_metrics(y, y[:2])
    with pytest.raises(ValueError):
        lrf.compute_metrics(np.array([]), np.array([]))


def test_model_single_layer_and_validation():
    with pytest.raises(ValueError):
        lrf.ReturnLSTM(4, hidden=0)
    with pytest.raises(ValueError):
        lrf.ReturnLSTM(4, layers=1, dropout=1.5)
    m = lrf.ReturnLSTM(4, hidden=8, layers=1, dropout=0.5)
    out = m(torch.zeros(3, 5, 4))
    assert out.shape == (3,)
    assert torch.isfinite(out).all()


def test_resolve_device_cpu_and_auto():
    assert lrf.resolve_device("cpu").type == "cpu"
    assert lrf.resolve_device("auto").type in {"cpu", "cuda", "mps"}


# ----------------------------------------------------------------------------- end to end
def _write_synth_csv(path, n=320):
    df = make_prices(n)
    df.to_csv(path, index=False)


def test_end_to_end_reproducible_and_artifacts(tmp_path):
    csv = tmp_path / "prices.csv"
    _write_synth_csv(csv)
    out1, out2 = tmp_path / "run1", tmp_path / "run2"
    common = [
        "--csv", str(csv), "--no-download", "--lookback", "10", "--embargo", "10",
        "--epochs", "3", "--patience", "3", "--batch-size", "32", "--device", "cpu",
        "--min-samples", "10", "--seed", "123", "--log-level", "WARNING",
    ]
    assert lrf.main(common + ["--out-dir", str(out1)]) == 0
    assert lrf.main(common + ["--out-dir", str(out2)]) == 0

    for fname in ("metrics.json", "predictions_test.csv", "train_history.csv", "best_model.pt"):
        assert (out1 / fname).exists()
    m1 = json.loads((out1 / "metrics.json").read_text(encoding="utf-8"))
    m2 = json.loads((out2 / "metrics.json").read_text(encoding="utf-8"))
    assert m1["test"] == m2["test"]
    assert m1["split"] == m2["split"]
    p1 = pd.read_csv(out1 / "predictions_test.csv")
    p2 = pd.read_csv(out2 / "predictions_test.csv")
    np.testing.assert_allclose(p1["y_pred"], p2["y_pred"], rtol=0, atol=1e-6)
    assert list(p1.columns) == ["date", "y_true", "y_pred", "y_zero", "y_train_mean", "y_persistence"]
    assert p1["date"].is_monotonic_increasing
    assert "mse_skill_vs_zero" in m1
    ckpt = torch.load(out1 / "best_model.pt", map_location="cpu", weights_only=True)
    assert ckpt["feature_columns"] == list(lrf.FEATURE_COLUMNS)
    assert ckpt["scaler"]["y_mean"] == pytest.approx(m1["scaler"]["y_mean"])


def test_cli_validation_returns_exit_code(tmp_path, caplog):
    csv = tmp_path / "prices.csv"
    _write_synth_csv(csv)
    assert lrf.main(["--csv", str(csv), "--lookback", "1", "--out-dir", str(tmp_path / "o")]) == 2
    assert lrf.main(["--csv", str(tmp_path / "missing.csv"), "--out-dir", str(tmp_path / "o")]) == 2