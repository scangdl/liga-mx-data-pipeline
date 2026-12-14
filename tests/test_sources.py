"""Data-source tests with deterministic local/network doubles."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd

from liga_mx.data import sources


class JSONResponse:
    def __init__(self, payload, headers=None):
        self.payload = payload
        self.status = 200
        self.status_code = 200
        self.headers = headers or {}

    def read(self):
        return json.dumps(self.payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def json(self):
        return self.payload

    def raise_for_status(self):
        return None


def test_download_football_data_normalizes_schema(tmp_path, monkeypatch):
    output = tmp_path / "football.csv"
    monkeypatch.setattr("liga_mx.data.sources.get_path", lambda name: output)

    def fake_run(command, check):
        pd.DataFrame(
            {
                "Date": ["01/08/2026"],
                "Season": ["2026/2027"],
                "Home": ["Club America"],
                "Away": ["Tigres UANL"],
                "HG": [2],
                "AG": [1],
                "Res": ["H"],
                "PSCH": [1.8],
                "PSCD": [3.5],
                "PSCA": [4.0],
            }
        ).to_csv(output, index=False, encoding="utf-8-sig")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(sources.subprocess, "run", fake_run)
    frame = sources.download_football_data()

    assert len(frame) == 1
    assert frame.iloc[0]["hs"] == 2
    assert frame.iloc[0]["odd_h_psc"] == 1.8
    assert pd.api.types.is_datetime64_any_dtype(frame["date"])


def test_espn_fixtures_preserves_moneylines_and_deduplicates(tmp_path, monkeypatch):
    output = tmp_path / "fixtures.json"
    event = {
        "id": "e1",
        "date": "2026-12-10T02:00Z",
        "competitions": [
            {
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": "Club America"}},
                    {"homeAway": "away", "team": {"displayName": "Tigres UANL"}},
                ],
                "status": {"type": {"state": "pre"}},
                "odds": [
                    {
                        "provider": {"name": "DraftKings"},
                        "overUnder": 2.5,
                        "homeTeamOdds": {"moneyLine": -110},
                        "awayTeamOdds": {"moneyLine": 120},
                        "drawOdds": {"moneyLine": 240},
                        "total": {
                            "over": {"close": {"odds": "+100"}},
                            "under": {"close": {"odds": "-120"}},
                        },
                    }
                ],
            }
        ],
    }
    monkeypatch.setattr(
        sources.urllib.request,
        "urlopen",
        lambda *args, **kwargs: JSONResponse({"events": [event, event]}),
    )

    fixtures = sources.fetch_espn_fixtures(lookahead_days=0, output_path=output)

    assert len(fixtures) == 1
    assert fixtures[0]["ml_home"] == -110
    assert fixtures[0]["ml_away"] == 120
    assert output.exists()


def test_fetch_odds_api_flattens_prices_and_appends_history(tmp_path, monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "test-key")
    output = tmp_path / "jornada.csv"
    history = tmp_path / "history.csv"
    paths = {
        "odds_api_jornada": output,
        "odds_history": history,
        "odds_api_snapshot": tmp_path / "snapshot.json",
    }
    monkeypatch.setattr(sources, "get_path", paths.__getitem__)
    event = {
        "home_team": "Club America",
        "away_team": "Tigres UANL",
        "commence_time": "2026-12-10T02:00:00Z",
        "bookmakers": [
            {
                "markets": [
                    {
                        "key": "totals",
                        "outcomes": [
                            {"name": "Over", "point": 2.5, "price": 2.0},
                            {"name": "Under", "point": 2.5, "price": 1.8},
                        ],
                    },
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": "Club America", "price": 1.8},
                            {"name": "Draw", "price": 3.4},
                            {"name": "Tigres UANL", "price": 4.2},
                        ],
                    },
                ]
            }
        ],
    }
    monkeypatch.setattr(
        sources.urllib.request, "urlopen", lambda *args, **kwargs: JSONResponse([event])
    )

    frame = sources.fetch_odds_api(output_path=output, history_path=history)

    assert frame.iloc[0]["over25_med"] == 2.0
    assert frame.iloc[0]["h2h_h_med"] == 1.8
    assert len(pd.read_csv(history)) == 1
    assert paths["odds_api_snapshot"].exists()


def test_api_football_fetcher(tmp_path, monkeypatch):
    monkeypatch.setenv("API_FOOTBALL_KEY", "test-key")
    monkeypatch.setattr(sources, "get_path", lambda name: tmp_path)
    monkeypatch.setattr(sources.time, "sleep", lambda seconds: None)
    payload = {
        "response": [
            {
                "fixture": {
                    "id": 1,
                    "date": "2024-08-01T00:00:00+00:00",
                    "status": {"short": "FT"},
                },
                "teams": {"home": {"name": "Club America"}, "away": {"name": "Tigres UANL"}},
                "goals": {"home": 2, "away": 1},
                "bookmakers": [
                    {
                        "bets": [
                            {
                                "name": "Match Winner",
                                "values": [
                                    {"value": "Home", "odd": "1.8"},
                                    {"value": "Draw", "odd": "3.4"},
                                    {"value": "Away", "odd": "4.2"},
                                ],
                            },
                            {
                                "name": "Over/Under 2.5",
                                "values": [
                                    {"value": "Over 2.5", "odd": "2.0"},
                                    {"value": "Under 2.5", "odd": "1.8"},
                                ],
                            },
                        ]
                    }
                ],
            }
        ]
    }
    monkeypatch.setattr(sources.requests, "get", lambda *args, **kwargs: JSONResponse(payload))

    frame = sources.fetch_api_football_odds(output_path=tmp_path / "api.parquet", seasons=[2024])

    assert len(frame) == 1
    assert frame.iloc[0]["odds_home"] == 1.8
    assert frame.iloc[0]["res_1x2"] == 1


def test_sportmonks_fetcher(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTMONKS_TOKEN", "test-token")
    monkeypatch.setattr(sources, "get_path", lambda name: tmp_path)
    monkeypatch.setattr(sources.time, "sleep", lambda seconds: None)
    leagues = {"data": [{"id": 144, "name": "Liga MX"}]}
    fixtures = {
        "data": [
            {
                "id": 1,
                "starting_at": "2024-08-01 00:00:00",
                "participants": [{"name": "Club America"}, {"name": "Tigres UANL"}],
                "scores": [{"score": 2}, {"score": 1}],
                "predictions": [{"type": "btts", "predictions": {"yes": 0.7, "no": 0.3}}],
                "odds": [
                    {
                        "bookmaker": {"name": "Bet365"},
                        "markets": [
                            {
                                "name": "Match Winner",
                                "outcomes": [
                                    {"name": "Home", "odds": 1.8},
                                    {"name": "Draw", "odds": 3.4},
                                    {"name": "Away", "odds": 4.2},
                                ],
                            },
                            {
                                "name": "Both Teams To Score",
                                "outcomes": [
                                    {"name": "Yes", "odds": 1.9},
                                    {"name": "No", "odds": 2.0},
                                ],
                            },
                            {
                                "name": "Over/Under",
                                "outcomes": [
                                    {"name": "Over 2.5", "odds": 2.0},
                                    {"name": "Under 2.5", "odds": 1.8},
                                ],
                            },
                        ],
                    }
                ],
                "status": {"short": "FT"},
            }
        ]
    }

    def fake_get(url, **kwargs):
        return JSONResponse(leagues if url.endswith("/leagues") else fixtures)

    monkeypatch.setattr(sources.requests, "get", fake_get)
    frame = sources.fetch_sportmonks_odds(
        output_path=tmp_path / "sportmonks.parquet", seasons=[2024]
    )

    assert len(frame) == 1
    assert frame.iloc[0]["btts_yes_prob"] == 0.7
    assert frame.iloc[0]["odds_home"] == 1.8


def test_median_handles_even_and_odd_inputs():
    assert sources._median([1.0, 3.0, 2.0]) == 2.0
    assert sources._median([1.0, 4.0, 2.0, 3.0]) == 2.5
