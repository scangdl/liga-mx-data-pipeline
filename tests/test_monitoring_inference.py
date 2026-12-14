"""Monitoring must evaluate the exact production BTTS inference path."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from liga_mx.models import BTTSModel
from liga_mx.monitoring import DecayDetector, MonthlyBacktest


class ProductionModelSpy:
    def __init__(self):
        self.bundle = SimpleNamespace(version="spy", features=["elo_h"])
        self.calls = 0
        self.seen_columns = None

    def predict_proba(self, frame):
        self.calls += 1
        self.seen_columns = set(frame.columns)
        return np.linspace(0.1, 0.9, len(frame))


def _features(rows=24):
    return pd.DataFrame(
        {
            "date": pd.date_range("2026-11-01", periods=rows, freq="D"),
            "home": ["America"] * rows,
            "away": ["Tigres"] * rows,
            "elo_h": np.arange(rows, dtype=float),
            "btts": np.arange(rows) % 2,
        }
    )


def _patch_model_load(monkeypatch, spy):
    monkeypatch.setattr(BTTSModel, "load", classmethod(lambda cls, path: spy))


def _write_v2_bundle(path):
    scaler = StandardScaler()
    train = pd.DataFrame({"elo_h": [0.0, 1.0, 2.0, 3.0]})
    estimator = LogisticRegression().fit(scaler.fit_transform(train), [0, 0, 1, 1])
    with path.open("wb") as file:
        pickle.dump(
            {
                "model": estimator,
                "features": ["elo_h"],
                "scaler": scaler,
                "impute_means": {"elo_h": 1.5},
            },
            file,
        )


def test_monthly_backtest_uses_production_model_inference(tmp_path, monkeypatch):
    spy = ProductionModelSpy()
    _patch_model_load(monkeypatch, spy)
    features_path = tmp_path / "features.parquet"
    historical = _features(10)
    historical["date"] = pd.date_range("2026-10-01", periods=10, freq="D")
    pd.concat([historical, _features()], ignore_index=True).to_parquet(features_path, index=False)
    model_path = tmp_path / "btts.pkl"
    model_path.write_bytes(b"not-a-pickle")

    paths = {
        "btts_model_v3": model_path,
        "features_parquet": features_path,
        "monthly_backtest_history": tmp_path / "monthly.csv",
        "predictions_dir": tmp_path,
    }
    monkeypatch.setattr("liga_mx.monitoring.backtest.get_path", paths.__getitem__)
    monkeypatch.setattr("liga_mx.monitoring.backtest.add_advanced_features", lambda df: df)

    result = MonthlyBacktest().run()

    assert result["status"] == "completed"
    assert spy.calls == 1
    assert {"home", "away", "elo_h"}.issubset(spy.seen_columns)
    assert result["metrics"]["n_matches"] == 24


def test_decay_detector_uses_production_model_inference(tmp_path, monkeypatch):
    spy = ProductionModelSpy()
    _patch_model_load(monkeypatch, spy)
    features_path = tmp_path / "features.parquet"
    _features().to_parquet(features_path, index=False)
    model_path = tmp_path / "btts.pkl"
    model_path.write_bytes(b"not-a-pickle")
    history_path = tmp_path / "monthly.csv"
    pd.DataFrame(
        {
            "brier": [0.25, 0.25, 0.25],
            "auc": [0.6, 0.6, 0.6],
            "btts_rate": [0.5, 0.5, 0.5],
        }
    ).to_csv(history_path, index=False)

    paths = {
        "btts_model_v3": model_path,
        "features_parquet": features_path,
        "monthly_backtest_history": history_path,
        "decay_snapshots": tmp_path / "decay.csv",
    }
    monkeypatch.setattr("liga_mx.monitoring.decay_detector.get_path", paths.__getitem__)
    monkeypatch.setattr("liga_mx.monitoring.decay_detector.add_advanced_features", lambda df: df)
    monkeypatch.setattr(DecayDetector, "_send_telegram_alert", lambda self, *args, **kwargs: True)
    monkeypatch.setattr(DecayDetector, "_send_whatsapp_alert", lambda self, *args, **kwargs: True)

    result = DecayDetector().run()

    assert result["status"] == "completed"
    assert spy.calls == 1
    assert {"home", "away", "elo_h"}.issubset(spy.seen_columns)


def test_v2_bundle_works_in_cli_and_monitors(tmp_path, monkeypatch, sample_master):
    from liga_mx.cli import commands
    from liga_mx.features import StateBuilder

    bundle_path = tmp_path / "btts_v2.pkl"
    _write_v2_bundle(bundle_path)
    loaded = BTTSModel.load(bundle_path)
    probe = pd.DataFrame({"elo_h": [0.0, 3.0]})
    assert loaded.bundle.version == "v2"
    assert loaded.predict_proba(probe).shape == (2,)

    master_path = tmp_path / "master.parquet"
    sample_master.to_parquet(master_path, index=False)
    builder = StateBuilder(sample_master.copy())
    builder.build_all()
    state = builder.get_current_state()
    fixtures = [
        {
            "id": "v2-fixture",
            "date": "2024-07-28T01:00:00Z",
            "home": "America",
            "away": "Chivas",
            "state": "pre",
        }
    ]
    cli_paths = {
        "btts_model_v3": bundle_path,
        "master_parquet": master_path,
        "odds_api_jornada": tmp_path / "missing_odds.csv",
    }
    monkeypatch.setattr(commands, "_setup_config", lambda config: None)
    monkeypatch.setattr(commands, "get_path", cli_paths.__getitem__)
    monkeypatch.setattr(commands, "build_state_for_inference", lambda path: state)
    monkeypatch.setattr(commands, "fetch_espn_fixtures", lambda: fixtures)
    output = tmp_path / "cli" / "btts.csv"

    commands.predict(config=None, market="btts", output=output)

    saved = pd.read_csv(output)
    assert len(saved) == 1
    expected_cli = loaded.predict_proba(saved[["elo_h"]])
    np.testing.assert_allclose(saved["p_btts"], expected_cli)

    features_path = tmp_path / "monitor_features.parquet"
    historical = _features(10)
    historical["date"] = pd.date_range("2026-10-01", periods=10, freq="D")
    pd.concat([historical, _features()], ignore_index=True).to_parquet(features_path, index=False)
    history_path = tmp_path / "monthly.csv"
    pd.DataFrame(
        {
            "brier": [0.25, 0.25, 0.25],
            "auc": [0.6, 0.6, 0.6],
            "btts_rate": [0.5, 0.5, 0.5],
        }
    ).to_csv(history_path, index=False)
    monitor_paths = {
        "btts_model_v3": tmp_path / "missing_v3.pkl",
        "btts_model": bundle_path,
        "features_parquet": features_path,
        "monthly_backtest_history": history_path,
        "predictions_dir": tmp_path,
        "decay_snapshots": tmp_path / "decay.csv",
    }
    monkeypatch.setattr("liga_mx.monitoring.backtest.get_path", monitor_paths.__getitem__)
    monkeypatch.setattr("liga_mx.monitoring.backtest.add_advanced_features", lambda df: df)
    monkeypatch.setattr("liga_mx.monitoring.decay_detector.get_path", monitor_paths.__getitem__)
    monkeypatch.setattr("liga_mx.monitoring.decay_detector.add_advanced_features", lambda df: df)
    monkeypatch.setattr(DecayDetector, "_send_telegram_alert", lambda self, *args, **kwargs: True)
    monkeypatch.setattr(DecayDetector, "_send_whatsapp_alert", lambda self, *args, **kwargs: True)

    backtest_result = MonthlyBacktest().run()
    decay_result = DecayDetector().run()

    assert backtest_result["status"] == "completed"
    assert decay_result["status"] == "completed"
    assert backtest_result["metrics"]["model_version"] == "v2"
