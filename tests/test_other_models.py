"""Training and serialization tests for Over 2.5 and 1X2 models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from liga_mx.models import OneXTwoModel, Over25Model


class BinaryEstimator:
    def __init__(self, **kwargs):
        pass

    def fit(self, X, y, **kwargs):
        self.feature_importances_ = np.zeros(X.shape[1])
        return self

    def predict_proba(self, X):
        positive = np.full(len(X), 0.25)
        return np.column_stack([1.0 - positive, positive])


class MulticlassEstimator(BinaryEstimator):
    validation_rows = []
    validation_data = []
    prediction_data = []
    fit_data = []

    def fit(self, X, y, eval_set=None, **kwargs):
        super().fit(X, y)
        self.__class__.fit_data.append(X.copy())
        if eval_set:
            self.__class__.validation_rows.append(len(eval_set[0][0]))
            self.__class__.validation_data.append(eval_set[0][0].copy())
        return self

    def predict_proba(self, X):
        self.__class__.prediction_data.append(X.copy())
        return np.tile([0.5, 0.3, 0.2], (len(X), 1))


def _frame(features, target, values):
    n = 120
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="D"),
            "home": ["America"] * n,
            "away": ["Tigres"] * n,
            target: values,
        }
    )
    for index, feature in enumerate(features):
        frame[feature] = rng.normal(index + 1.0, 0.1, n)
    return frame


def _patch_paths(monkeypatch, module, tmp_path):
    monkeypatch.setattr(f"liga_mx.models.{module}.add_advanced_features", lambda df: df)
    monkeypatch.setattr(f"liga_mx.models.{module}.get_path", lambda name: tmp_path)


def test_over25_train_save_load_roundtrip(tmp_path, monkeypatch):
    _patch_paths(monkeypatch, "over25", tmp_path)
    monkeypatch.setattr("liga_mx.models.over25.XGBClassifier", BinaryEstimator)
    model = Over25Model()
    model.bundle.train_cut = "2024-03-01"
    frame = _frame(model.feature_set, "over25", np.arange(120) % 2)
    path = tmp_path / "features.parquet"
    frame.to_parquet(path, index=False)

    metrics = model.train(path)
    assert set(metrics) == {"auc", "brier", "logloss", "acc"}
    bundle_path = model.save(tmp_path / "over25.pkl")
    loaded = Over25Model.load(bundle_path)
    np.testing.assert_allclose(loaded.predict_proba(frame.iloc[:2]), [0.25, 0.25])


def test_one_x_two_early_stopping_uses_validation_not_test(tmp_path, monkeypatch):
    _patch_paths(monkeypatch, "one_x_two", tmp_path)
    monkeypatch.setattr("liga_mx.models.one_x_two.XGBClassifier", MulticlassEstimator)
    MulticlassEstimator.validation_rows.clear()
    model = OneXTwoModel()
    model.bundle.train_cut = "2024-03-01"
    frame = _frame(model.feature_set, "res_1x2", np.tile(["H", "D", "A"], 40))
    path = tmp_path / "features.parquet"
    frame.to_parquet(path, index=False)

    model.train(path)

    assert MulticlassEstimator.validation_rows == [12]


def test_one_x_two_preprocessing_uses_fit_rows_only(tmp_path, monkeypatch):
    _patch_paths(monkeypatch, "one_x_two", tmp_path)
    monkeypatch.setattr("liga_mx.models.one_x_two.XGBClassifier", MulticlassEstimator)
    MulticlassEstimator.validation_data.clear()
    MulticlassEstimator.prediction_data.clear()
    model = OneXTwoModel()
    model.feature_set = ["elo_h"]
    model.bundle.features = ["elo_h"]
    model.bundle.train_cut = "2024-03-01"
    frame = _frame(model.feature_set, "res_1x2", np.tile(["H", "D", "A"], 40))
    frame["elo_h"] = np.arange(len(frame), dtype=float)
    frame.loc[[0, 48, 60], "elo_h"] = np.nan
    path = tmp_path / "features.parquet"
    frame.to_parquet(path, index=False)

    model.train(path)

    development = frame[frame["date"] < pd.Timestamp(model.bundle.train_cut)]
    validation_size = max(10, int(len(development) * 0.2))
    fit_raw = development.iloc[:-validation_size][model.feature_set]
    validation_raw = development.iloc[-validation_size:][model.feature_set]
    test_raw = frame[frame["date"] >= pd.Timestamp(model.bundle.train_cut)][model.feature_set]
    fit_means = fit_raw.mean()
    fit_imputed = fit_raw.fillna(fit_means).to_numpy()
    center = fit_imputed.mean(axis=0)
    scale = fit_imputed.std(axis=0)
    scale[scale == 0] = 1.0

    assert model.bundle.impute_means == fit_means.to_dict()
    np.testing.assert_allclose(model.bundle.scaler.mean_, center)
    np.testing.assert_allclose(model.bundle.scaler.scale_, scale)
    expected_validation = (validation_raw.fillna(fit_means).to_numpy() - center) / scale
    expected_test = (test_raw.fillna(fit_means).to_numpy() - center) / scale
    np.testing.assert_allclose(MulticlassEstimator.validation_data[0], expected_validation)
    np.testing.assert_allclose(MulticlassEstimator.prediction_data[0], expected_test)


@pytest.mark.parametrize("values", [np.tile([-1, 0, 1], 40), np.tile(["A", "D", "H"], 40)])
def test_one_x_two_target_formats_and_save_load(tmp_path, monkeypatch, values):
    _patch_paths(monkeypatch, "one_x_two", tmp_path)
    monkeypatch.setattr("liga_mx.models.one_x_two.XGBClassifier", MulticlassEstimator)
    model = OneXTwoModel()
    model.bundle.train_cut = "2024-03-01"
    frame = _frame(model.feature_set, "res_1x2", values)
    path = tmp_path / "features.parquet"
    frame.to_parquet(path, index=False)

    model.train(path)
    bundle_path = model.save(tmp_path / "one_x_two.pkl")
    loaded = OneXTwoModel.load(bundle_path)

    np.testing.assert_allclose(
        loaded.predict_proba(frame.iloc[:2]), np.tile([0.5, 0.3, 0.2], (2, 1))
    )
    assert loaded.predict(frame.iloc[:1]).tolist() == ["H"]


def test_one_x_two_validation_does_not_split_match_dates(tmp_path, monkeypatch):
    _patch_paths(monkeypatch, "one_x_two", tmp_path)
    monkeypatch.setattr("liga_mx.models.one_x_two.XGBClassifier", MulticlassEstimator)
    MulticlassEstimator.fit_data.clear()
    MulticlassEstimator.validation_data.clear()
    model = OneXTwoModel()
    model.feature_set = ["elo_h"]
    model.bundle.features = ["elo_h"]
    model.bundle.train_cut = "2024-03-01"
    frame = _frame(model.feature_set, "res_1x2", np.tile(["H", "D", "A"], 40))
    frame.loc[47, "date"] = frame.loc[48, "date"]
    frame["elo_h"] = frame["date"].map(pd.Timestamp.toordinal).astype(float)
    path = tmp_path / "features.parquet"
    frame.to_parquet(path, index=False)

    model.train(path)

    scaler = model.bundle.scaler
    fit_values = MulticlassEstimator.fit_data[0][:, 0] * scaler.scale_[0] + scaler.mean_[0]
    validation_values = (
        MulticlassEstimator.validation_data[0][:, 0] * scaler.scale_[0] + scaler.mean_[0]
    )
    assert max(fit_values) < min(validation_values)
