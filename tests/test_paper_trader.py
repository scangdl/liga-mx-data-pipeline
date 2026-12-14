"""Paper trading feature, staking, placement, and settlement tests."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from liga_mx.features import StateBuilder
from liga_mx.trading import KellyStakeCalculator, PaperTrader


def test_kelly_calculator_respects_edge_and_cap():
    calculator = KellyStakeCalculator(kelly_fraction=0.25, stake_cap=0.05)
    assert calculator.calculate(0.4, 2.0, 1000) == 0.0
    assert calculator.calculate(0.6, 2.0, 1000) == 50.0
    assert calculator.calculate(0.9, 2.0, 1000) == 50.0
    assert calculator.calculate(0.6, 1.0, 1000) == 0.0
    assert calculator.calculate(1.0, 2.0, 1000) == 0.0


def test_fixture_features_include_tournament_table(sample_master, tmp_path, monkeypatch):
    master_path = tmp_path / "master.parquet"
    sample_master.to_parquet(master_path, index=False)
    monkeypatch.setattr("liga_mx.trading.paper_trader.get_path", lambda name: master_path)
    builder = StateBuilder(sample_master)
    builder.build_all()
    trader = PaperTrader.__new__(PaperTrader)
    trader.state = builder.get_current_state()

    features = trader._fixture_features("America", "Chivas", pd.Timestamp("2024-07-27"))

    assert pd.notna(features["pos_table_h"])
    assert pd.notna(features["ppg_table_h"])
    assert features["rest_h"] == 7
    assert features["rest_a"] == 6


def _prepare_trader(sample_master, tmp_path, monkeypatch, market):
    master = sample_master.copy()
    master.loc[master.index[-1], ["hs", "as_", "res_1x2"]] = [2, 1, "H"]
    master_path = tmp_path / "master.parquet"
    master.to_parquet(master_path, index=False)
    fixtures_path = tmp_path / "fixtures.json"
    fixtures_path.write_text(
        json.dumps(
            [
                {
                    "id": "f1",
                    "date": "2024-07-28T01:00:00Z",
                    "home": "America",
                    "away": "Chivas",
                    "state": "pre",
                    "line": 2.5,
                    "over_ml": 100,
                }
            ]
        )
    )
    odds_path = tmp_path / "odds.csv"
    pd.DataFrame(
        {
            "commence": ["2024-07-28T01:00:00Z"],
            "home": ["America"],
            "away": ["Chivas"],
            "over25_med": [2.0],
            "ou_line": [2.5],
            "h2h_h_med": [2.5],
            "h2h_d_med": [3.2],
            "h2h_a_med": [4.0],
        }
    ).to_csv(odds_path, index=False)
    history_path = tmp_path / "history.csv"
    pd.DataFrame(
        {
            "home": ["America"],
            "away": ["Chivas"],
            "commence": ["2024-07-28T01:00:00Z"],
            "fetched_at": ["2024-07-27T00:00:00Z"],
            "over25_med": [2.0],
            "h2h_h_med": [2.5],
            "h2h_d_med": [3.2],
            "h2h_a_med": [4.0],
        }
    ).to_csv(history_path, index=False)
    paths = {
        "master_parquet": master_path,
        "espn_fixtures": fixtures_path,
        "odds_api_jornada": odds_path,
        "odds_history": history_path,
        "paper_trades_over25": tmp_path / "trades_over25.csv",
        "paper_trades_1x2": tmp_path / "trades_1x2.csv",
        "paper_state_over25": tmp_path / "state_over25.json",
        "paper_state_1x2": tmp_path / "state_1x2.json",
        "data_dir": tmp_path,
    }
    monkeypatch.setattr("liga_mx.trading.paper_trader.get_path", paths.__getitem__)
    builder = StateBuilder(master)
    builder.build_all()
    monkeypatch.setattr(
        "liga_mx.trading.paper_trader.build_state_for_inference",
        lambda path: builder.get_current_state(),
    )
    monkeypatch.setattr(PaperTrader, "_load_odds_complete", lambda self: None)

    if market == "over25":

        class Model:
            bundle = SimpleNamespace(features=["elo_h"], impute_means={"elo_h": 0.0}, scaler=None)

            def predict_proba(self, frame):
                return np.full(len(frame), 0.8)
    else:

        class Model:
            bundle = SimpleNamespace(features=["elo_h"], impute_means={"elo_h": 0.0}, scaler=None)

            def predict_proba(self, frame):
                return np.tile([0.5, 0.3, 0.2], (len(frame), 1))

    def load_models(self):
        self.models = {market: Model()}

    monkeypatch.setattr(PaperTrader, "_load_models", load_models)
    monkeypatch.setattr("liga_mx.data.sources.download_football_data", lambda: master)
    return PaperTrader(initial_bankroll=1000.0, edge_min=0.04, stake_cap=0.05), paths


@pytest.mark.parametrize(
    "market,expected_stake,expected_pnl,expected_bankroll",
    [("over25", 50.0, 50.0, 1050.0), ("1x2", 41.67, 62.51, 1062.51)],
)
def test_place_deduplicate_and_settle(
    sample_master, tmp_path, monkeypatch, market, expected_stake, expected_pnl, expected_bankroll
):
    trader, paths = _prepare_trader(sample_master, tmp_path, monkeypatch, market)

    placed = trader.place(market)
    assert placed.iloc[0]["status"] == "OPEN"
    assert placed.iloc[0]["stake"] == expected_stake
    assert trader.place(market).empty

    settled = trader.settle(market)
    row = settled.iloc[0]
    assert row["status"] == "SETTLED"
    assert row["result"] == "WIN"
    assert row["pnl"] == expected_pnl
    state = json.loads(paths[f"paper_state_{market}"].read_text())
    assert state["bankroll"] == expected_bankroll


def test_settle_uses_result_available_only_in_fresh_download(sample_master, tmp_path, monkeypatch):
    trader, paths = _prepare_trader(sample_master, tmp_path, monkeypatch, "over25")
    trader.place("over25")
    # Master still has the fixture as unplayed; only the fresh frame has its result.
    sample_master.to_parquet(paths["master_parquet"], index=False)
    fresh_result = sample_master.iloc[[-1]].copy()
    fresh_result.loc[:, ["hs", "as_", "res_1x2"]] = [2, 1, "H"]
    monkeypatch.setattr("liga_mx.data.sources.download_football_data", lambda: fresh_result)

    settled = trader.settle("over25")

    assert settled.iloc[0]["status"] == "SETTLED"
    assert settled.iloc[0]["result"] == "WIN"
    assert settled.iloc[0]["pnl"] == pytest.approx(50.0)


def test_settle_clv_uses_matching_pre_kickoff_snapshot_for_repeated_pairing(
    sample_master, tmp_path, monkeypatch
):
    trader, paths = _prepare_trader(sample_master, tmp_path, monkeypatch, "over25")
    trader.place("over25")
    pd.DataFrame(
        {
            "home": ["America"] * 3,
            "away": ["Chivas"] * 3,
            "commence": [
                "2024-07-28T01:00:00Z",
                "2024-07-28T01:00:00Z",
                "2024-08-28T01:00:00Z",
            ],
            "fetched_at": [
                "2024-07-27T00:00:00Z",
                "2024-07-28T02:00:00Z",
                "2024-08-27T00:00:00Z",
            ],
            "over25_med": [1.85, 7.0, 3.5],
            "h2h_h_med": [2.5, 7.0, 3.5],
            "h2h_d_med": [3.2, 7.0, 3.5],
            "h2h_a_med": [4.0, 7.0, 3.5],
        }
    ).to_csv(paths["odds_history"], index=False)

    settled = trader.settle("over25")

    assert settled.iloc[0]["close_odds"] == pytest.approx(1.85)


def test_settle_clv_never_substitutes_post_kickoff_snapshot_for_repeated_pairing(
    sample_master, tmp_path, monkeypatch
):
    trader, paths = _prepare_trader(sample_master, tmp_path, monkeypatch, "over25")
    trader.place("over25")
    pd.DataFrame(
        {
            "home": ["America"] * 2,
            "away": ["Chivas"] * 2,
            "commence": ["2024-07-28T01:00:00Z", "2024-08-28T01:00:00Z"],
            "fetched_at": ["2024-07-28T02:00:00Z", "2024-08-27T00:00:00Z"],
            "over25_med": [7.0, 3.5],
            "h2h_h_med": [7.0, 3.5],
            "h2h_d_med": [7.0, 3.5],
            "h2h_a_med": [7.0, 3.5],
        }
    ).to_csv(paths["odds_history"], index=False)

    settled = trader.settle("over25")

    assert pd.isna(settled.iloc[0]["close_odds"])


@pytest.mark.parametrize("history_mode", ["absent", "unreadable", "post_only", "nan_pre"])
def test_settle_1x2_uses_complete_odds_when_history_has_no_closing_line(
    sample_master, tmp_path, monkeypatch, history_mode
):
    trader, paths = _prepare_trader(sample_master, tmp_path, monkeypatch, "1x2")
    trader.place("1x2")
    if history_mode == "absent":
        paths["odds_history"].unlink()
    elif history_mode == "unreadable":
        paths["odds_history"].write_bytes(b"\xff\xfe\x00")
    else:
        history = pd.read_csv(paths["odds_history"])
        if history_mode == "nan_pre":
            history[["h2h_h_med", "h2h_d_med", "h2h_a_med"]] = np.nan
        else:
            history["fetched_at"] = "2024-07-28T02:00:00Z"
        history.to_csv(paths["odds_history"], index=False)
    trader._odds_complete = pd.DataFrame(
        {
            "commence_norm": [pd.Timestamp("2024-07-27")],
            "home_norm": ["America"],
            "away_norm": ["Chivas"],
            "bookmaker": ["pinnacle"],
            "home_odds": [2.2],
            "draw_odds": [3.3],
            "away_odds": [4.4],
        }
    )

    settled = trader.settle("1x2")

    assert settled.iloc[0]["close_odds"] == pytest.approx(2.2)
    assert settled.iloc[0]["clv_pct"] == pytest.approx(13.64)


@pytest.mark.parametrize("market", ["over25", "1x2"])
def test_place_uses_fixture_h2h_odds_in_model_features(
    sample_master, tmp_path, monkeypatch, market
):
    trader, _ = _prepare_trader(sample_master, tmp_path, monkeypatch, market)
    model = trader.models[market]
    model.bundle.features = ["imp_h", "imp_d", "imp_a"]
    model.bundle.impute_means = {"imp_h": 0.0, "imp_d": 0.0, "imp_a": 0.0}
    predicted_frames = []

    def predict_proba(frame):
        predicted_frames.append(frame.copy())
        if market == "over25":
            return np.array([0.8])
        return np.array([[0.5, 0.3, 0.2]])

    model.predict_proba = predict_proba
    trader.place(market)

    implied = 1 / np.array([2.5, 3.2, 4.0])
    expected = implied / implied.sum()
    assert len(predicted_frames) == 1
    np.testing.assert_allclose(predicted_frames[0].iloc[0].to_numpy(dtype=float), expected)


def test_place_and_settle_all_delegate(monkeypatch):
    trader = PaperTrader.__new__(PaperTrader)
    calls = []
    monkeypatch.setattr(trader, "place", lambda market: calls.append(("place", market)))
    monkeypatch.setattr(trader, "settle", lambda market: calls.append(("settle", market)))
    trader.place_all()
    trader.settle_all()
    assert calls == [("place", "over25"), ("place", "1x2"), ("settle", "over25"), ("settle", "1x2")]


def test_closing_odds_complete_prefers_pinnacle():
    trader = PaperTrader.__new__(PaperTrader)
    trader._odds_complete = pd.DataFrame(
        {
            "commence_norm": [pd.Timestamp("2024-07-27")] * 2,
            "home_norm": ["America"] * 2,
            "away_norm": ["Chivas"] * 2,
            "bookmaker": ["bet365", "pinnacle"],
            "home_odds": [2.0, 2.1],
            "draw_odds": [3.0, 3.1],
            "away_odds": [4.0, 4.1],
        }
    )
    assert trader._get_closing_odds_complete("America", "Chivas", pd.Timestamp("2024-07-28")) == (
        2.1,
        3.1,
        4.1,
    )
