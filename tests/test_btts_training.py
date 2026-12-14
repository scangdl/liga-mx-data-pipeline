"""Regression tests for leakage-free BTTS ensemble training."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from liga_mx.models import BTTSModel


class TrainStub:
    def __init__(self, probability=0.25, **kwargs):
        self.probability = probability

    def fit(self, X, y, **kwargs):
        self.feature_importances_ = np.zeros(X.shape[1])
        return self

    def predict_proba(self, X):
        positive = np.full(len(X), self.probability)
        return np.column_stack([1.0 - positive, positive])


class BenterStub:
    instances = []

    def __init__(self):
        self.fitted = False
        self.train_end = None
        self.__class__.instances.append(self)

    @classmethod
    def load(cls, path):
        instance = cls()
        instance.fitted = True
        return instance

    def fit(self, path, train_end=None):
        self.train_end = pd.Timestamp(train_end)
        self.fitted = True
        return {}

    def predict_btts(self, home, away):
        return 0.6

    def save(self, path):
        return path


def _training_frame(feature_names):
    rng = np.random.default_rng(42)
    n = 1400
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", periods=n, freq="D"),
            "season": ["2026/2027"] * n,
            "home": ["America"] * n,
            "away": ["Tigres"] * n,
            "hs": np.ones(n),
            "as_": np.ones(n),
            "btts": np.arange(n) % 2,
        }
    )
    for index, feature in enumerate(feature_names):
        frame[feature] = rng.normal(index + 1.0, 0.1, n)
    return frame


def test_ensemble_weights_are_optimized_on_validation_not_test(tmp_path, monkeypatch):
    monkeypatch.setattr("liga_mx.models.btts.XGBClassifier", TrainStub)
    monkeypatch.setattr("liga_mx.models.btts.LogisticRegression", TrainStub)
    monkeypatch.setattr("liga_mx.models.btts.HAS_LGBM", False)
    monkeypatch.setattr("liga_mx.models.btts.BenterModel", BenterStub, raising=False)
    monkeypatch.setattr("liga_mx.models.btts.add_advanced_features", lambda df: df)
    monkeypatch.setattr("liga_mx.models.BenterModel", BenterStub)

    model = BTTSModel()
    model.training_window_seasons = 3
    model.calibration = None
    features_path = tmp_path / "features.parquet"
    _training_frame(model.feature_set).to_parquet(features_path, index=False)

    def fake_get_path(name):
        if name == "features_parquet":
            return features_path
        if name == "data_dir":
            return tmp_path
        raise AssertionError(name)

    monkeypatch.setattr("liga_mx.models.btts.get_path", fake_get_path)
    monkeypatch.setattr("liga_mx.config.get_path", fake_get_path)

    brier_lengths = []
    real_brier = __import__("sklearn.metrics", fromlist=["brier_score_loss"]).brier_score_loss

    def recording_brier(y_true, y_prob):
        brier_lengths.append(len(y_true))
        return real_brier(y_true, y_prob)

    monkeypatch.setattr("sklearn.metrics.brier_score_loss", recording_brier)
    monkeypatch.setattr("liga_mx.models.btts.brier_score_loss", recording_brier)

    def fake_minimize(loss, initial, **kwargs):
        loss(initial)
        return SimpleNamespace(x=initial)

    monkeypatch.setattr("liga_mx.models.btts.minimize", fake_minimize)
    model.train(features_path)

    development_rows = int(len(_training_frame(model.feature_set)) * 0.8)
    expected_validation_rows = int(development_rows * 0.15)
    assert brier_lengths[0] == expected_validation_rows


def test_adaptive_holdout_keeps_same_day_matches_together():
    model = BTTSModel()
    model.feature_set = ["elo_h"]
    model.training_window_seasons = 3
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2024-01-01"] * 2 + ["2024-01-02"] * 3 + ["2024-01-03"] * 4 + ["2024-01-04"]
            ),
            "season": ["2024/2025"] * 10,
            "elo_h": np.arange(10, dtype=float),
            "btts": np.arange(10) % 2,
        }
    )

    _, _, _, _, pool, is_test = model._prepare_data(frame)
    development = pool.loc[~is_test]
    test = pool.loc[is_test]

    assert len(development) + len(test) == len(frame)
    assert not development.empty
    assert not test.empty
    assert development["date"].max() < test["date"].min()
    assert set(development["date"]).isdisjoint(test["date"])


def test_all_training_partitions_keep_same_day_matches_together(tmp_path, monkeypatch):
    monkeypatch.setattr("liga_mx.models.btts.XGBClassifier", TrainStub)
    monkeypatch.setattr("liga_mx.models.btts.LogisticRegression", TrainStub)
    monkeypatch.setattr("liga_mx.models.btts.HAS_LGBM", False)
    monkeypatch.setattr("liga_mx.models.btts.BenterModel", BenterStub, raising=False)
    monkeypatch.setattr("liga_mx.models.btts.add_advanced_features", lambda df: df)
    monkeypatch.setattr(
        "liga_mx.models.btts.minimize", lambda *args, **kwargs: SimpleNamespace(x=args[1])
    )

    model = BTTSModel()
    model.training_window_seasons = 3
    model.calibration = "platt"
    frame = _training_frame(model.feature_set)
    frame["date"] = pd.Timestamp("2022-01-01") + pd.to_timedelta(
        np.arange(len(frame)) // 3, unit="D"
    )
    features_path = tmp_path / "features.parquet"
    frame.to_parquet(features_path, index=False)

    def fake_get_path(name):
        if name == "features_parquet":
            return features_path
        if name == "data_dir":
            return tmp_path
        raise AssertionError(name)

    monkeypatch.setattr("liga_mx.models.btts.get_path", fake_get_path)
    monkeypatch.setattr("liga_mx.config.get_path", fake_get_path)

    partitions = {}
    fit_dates = []
    original_scaler_fit = model._scaler.fit

    def record_fit_dates(X):
        fit_dates.extend(pd.to_datetime(frame.loc[X.index, "date"]).dt.normalize())
        return original_scaler_fit(X)

    monkeypatch.setattr(model._scaler, "fit", record_fit_dates)
    partition_order = iter(("validation", "calibration", "test"))
    original_component_predictions = model._component_predictions

    def record_partition_dates(X):
        if "test" not in partitions:
            partition = next(partition_order)
            partitions[partition] = pd.to_datetime(X["date"]).dt.normalize()
        return original_component_predictions(X)

    monkeypatch.setattr(model, "_component_predictions", record_partition_dates)
    model.train(features_path)
    partitions["fit"] = pd.DatetimeIndex(fit_dates)

    assert set(partitions) == {"fit", "validation", "calibration", "test"}
    ordered = ("fit", "validation", "calibration", "test")
    assert all(not partitions[name].empty for name in ordered)
    for earlier, later in zip(ordered, ordered[1:], strict=False):
        assert partitions[earlier].max() < partitions[later].min(), (earlier, later)
