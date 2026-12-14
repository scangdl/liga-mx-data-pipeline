"""Regression tests for BTTS ensemble serialization and inference."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from liga_mx.models import BTTSModel


class ConstantBinaryModel:
    def __init__(self, probability: float):
        self.probability = probability

    def predict_proba(self, X) -> np.ndarray:
        positive = np.full(len(X), self.probability, dtype=float)
        return np.column_stack([1.0 - positive, positive])


class ConstantBenterModel:
    def __init__(self, probability: float):
        self.probability = probability

    def predict_btts(self, home: str, away: str) -> float:
        return self.probability


def test_btts_save_load_preserves_full_ensemble_and_calibration(tmp_path):
    model = BTTSModel()
    model.feature_set = ["elo_h"]
    model.bundle.features = ["elo_h"]
    model.bundle.scaler = None
    model.bundle.impute_means = {"elo_h": 0.0}
    model.bundle.ensemble_weights = {"xgb": 0.2, "lr": 0.3, "benter": 0.5}
    model.model = ConstantBinaryModel(0.2)
    model._lr_model = ConstantBinaryModel(0.4)
    model._lgb_model = None
    model._benter_model = ConstantBenterModel(0.6)
    model._imputer = None
    model._platt = LogisticRegression().fit([[0.0], [1.0]], [0, 1])

    path = model.save(tmp_path / "btts.pkl")
    loaded = BTTSModel.load(path)
    fixtures = pd.DataFrame(
        {
            "home": ["America", "Chivas"],
            "away": ["Tigres", "Cruz Azul"],
            "elo_h": [1500.0, 1600.0],
        }
    )

    base_probability = 0.2 * 0.2 + 0.3 * 0.4 + 0.5 * 0.6
    expected = model._platt.predict_proba([[base_probability], [base_probability]])[:, 1]
    np.testing.assert_allclose(loaded.predict_proba(fixtures), expected)
    np.testing.assert_allclose(loaded.predict_proba(fixtures), model.predict_proba(fixtures))
