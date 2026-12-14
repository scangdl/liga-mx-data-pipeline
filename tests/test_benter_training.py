"""Regression tests for leakage-free Benter training."""

from __future__ import annotations

import pandas as pd

from liga_mx.models import BenterModel


def test_benter_fit_excludes_matches_on_and_after_train_end(tmp_path, monkeypatch):
    dates = pd.date_range("2024-01-01", periods=8, freq="D")
    frame = pd.DataFrame(
        {
            "date": dates,
            "home": ["America"] * 7 + ["Future FC"],
            "away": ["Tigres"] * 7 + ["Chivas"],
            "hs": [2, 1, 0, 3, 1, 2, 1, 5],
            "as_": [1, 0, 0, 2, 1, 0, 2, 5],
        }
    )
    path = tmp_path / "features.parquet"
    frame.to_parquet(path, index=False)
    monkeypatch.setattr("liga_mx.features.add_advanced_features", lambda df: df)

    model = BenterModel()
    model.max_iter = 2
    model.fit(path, train_end="2024-01-07")

    assert model.fitted
    assert model._ref_date == pd.Timestamp("2024-01-06")
    assert all(match["date_parsed"] < pd.Timestamp("2024-01-07") for match in model._train_matches)
    assert "Future FC" not in model.teams
