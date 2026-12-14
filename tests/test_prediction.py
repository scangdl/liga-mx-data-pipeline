"""End-to-end fixture prediction tests without network access."""

from __future__ import annotations

import numpy as np

from liga_mx.features import StateBuilder
from liga_mx.prediction import predict_fixtures


class BTTSSpy:
    feature_set = ["elo_h", "elo_a", "elo_diff", "rest_h", "rest_a", "imp_h", "imp_d", "imp_a"]

    def __init__(self):
        self.seen = None

    def predict_proba(self, frame):
        self.seen = frame.copy()
        return np.full(len(frame), 0.6)


def test_predict_btts_fixture_uses_prematch_state_and_moneylines(sample_master):
    builder = StateBuilder(sample_master)
    builder.build_all()
    state = builder.get_current_state()
    model = BTTSSpy()
    fixtures = [
        {
            "id": "fixture-1",
            "date": "2024-07-28T01:00:00Z",
            "home": "America",
            "away": "Chivas",
            "state": "pre",
            "ml_home": 100,
            "draw_ml": 100,
            "ml_away": 100,
        }
    ]

    result = predict_fixtures("btts", fixtures, model, state, sample_master)

    assert len(result) == 1
    assert result.iloc[0]["home"] == "America"
    assert result.iloc[0]["away"] == "Chivas"
    assert result.iloc[0]["p_btts"] == 0.6
    assert result.iloc[0]["fair_odds"] == 1.0 / 0.6
    assert result.iloc[0]["rest_h"] == 7
    assert result.iloc[0]["rest_a"] == 6
    assert model.seen.iloc[0]["imp_h"] == 1.0 / 3.0
    assert set(model.feature_set).issubset(model.seen.columns)


def test_cli_predict_writes_real_csv(tmp_path, monkeypatch):
    import pandas as pd

    from liga_mx.cli import commands

    output = tmp_path / "predictions" / "btts.csv"
    monkeypatch.setattr(commands, "_setup_config", lambda config: None)
    monkeypatch.setattr(commands.BTTSModel, "load", classmethod(lambda cls, path: BTTSSpy()))
    monkeypatch.setattr(commands, "build_state_for_inference", lambda path: {"state": "ok"})
    monkeypatch.setattr(commands.pd, "read_parquet", lambda path: pd.DataFrame({"date": []}))
    fixtures = [{"id": "f1", "state": "pre", "home": "America", "away": "Chivas"}]
    monkeypatch.setattr(commands, "fetch_espn_fixtures", lambda: fixtures)
    monkeypatch.setattr("liga_mx.data.sources.fetch_espn_fixtures", lambda: fixtures)

    def fake_predict(market, received_fixtures, model, state, master, odds_frame=None):
        assert market == "btts"
        assert received_fixtures == fixtures
        return pd.DataFrame(
            {
                "date": ["2026-12-10"],
                "home": ["America"],
                "away": ["Chivas"],
                "p_btts": [0.6],
                "fair_odds": [1.0 / 0.6],
            }
        )

    monkeypatch.setattr(commands, "predict_fixtures", fake_predict, raising=False)
    commands.predict(config=None, market="btts", output=output)

    saved = pd.read_csv(output)
    assert len(saved) == 1
    assert saved.iloc[0]["p_btts"] == 0.6
    from liga_mx.sealing import verify_prediction_seal

    assert verify_prediction_seal(output.with_suffix(".manifest.json"))


def test_predict_prefers_odds_api_h2h_prices(sample_master):
    import pandas as pd

    builder = StateBuilder(sample_master)
    builder.build_all()
    model = BTTSSpy()
    fixtures = [
        {
            "id": "fixture-1",
            "date": "2024-07-28T01:00:00Z",
            "home": "America",
            "away": "Chivas",
            "state": "pre",
            "ml_home": 100,
            "draw_ml": 100,
            "ml_away": 100,
        }
    ]
    odds = pd.DataFrame(
        {
            "commence": ["2024-07-28T01:00:00Z"],
            "home": ["America"],
            "away": ["Chivas"],
            "h2h_h_med": [2.0],
            "h2h_d_med": [4.0],
            "h2h_a_med": [5.0],
        }
    )

    result = predict_fixtures(
        "btts", fixtures, model, builder.get_current_state(), sample_master, odds_frame=odds
    )

    assert result.iloc[0]["odd_h"] == 2.0
    assert result.iloc[0]["odd_d"] == 4.0
    assert result.iloc[0]["odd_a"] == 5.0
    assert model.seen.iloc[0]["imp_h"] == (1 / 2) / (1 / 2 + 1 / 4 + 1 / 5)


def test_predict_1x2_returns_all_outcomes(sample_master):
    class OneXTwoSpy(BTTSSpy):
        def predict_proba(self, frame):
            self.seen = frame.copy()
            return np.tile([0.5, 0.3, 0.2], (len(frame), 1))

    builder = StateBuilder(sample_master)
    builder.build_all()
    fixtures = [
        {
            "id": "fixture-1",
            "date": "2024-07-28T01:00:00Z",
            "home": "America",
            "away": "Chivas",
            "state": "pre",
        }
    ]

    result = predict_fixtures(
        "1x2", fixtures, OneXTwoSpy(), builder.get_current_state(), sample_master
    )

    assert result.iloc[0]["prediction"] == "H"
    assert result.iloc[0]["p_H"] == 0.5
    assert result.iloc[0]["p_D"] == 0.3
    assert result.iloc[0]["p_A"] == 0.2
    assert result.iloc[0]["fair_odds_H"] == 2.0
