"""Integration test for master construction, enrichment, and versioning."""

from __future__ import annotations

import json

import pandas as pd

from liga_mx.data.master import build_master


def test_build_master_merges_sources_enriches_and_versions(tmp_path, monkeypatch):
    paths = {
        "data_dir": tmp_path,
        "kaggle_raw": tmp_path / "kaggle.csv",
        "football_data_odds": tmp_path / "football.csv",
        "espn_schedules": tmp_path / "espn.parquet",
        "master_parquet": tmp_path / "liga_mx_master.parquet",
        "master_csv": tmp_path / "liga_mx_master.csv",
    }
    monkeypatch.setattr("liga_mx.data.master.get_path", paths.__getitem__)

    pd.DataFrame(
        {
            "date": ["2012-01-09"],
            "home_team": ["America"],
            "away_team": ["Tigres"],
            "home_score": [1],
            "away_score": [1],
            "result_code": [0],
            "odds_home_pinnacle": [2.0],
            "odds_draw_pinnacle": [3.0],
            "odds_away_pinnacle": [4.0],
        }
    ).to_parquet(tmp_path / "ligamx_2012_2018.parquet", index=False)
    pd.DataFrame(
        {
            "MatchDate": ["2017-01-10"],
            "HomeTeam": ["America"],
            "AwayTeam": ["Tigres"],
            "FTHome": [2],
            "FTAway": [0],
            "FTResult": ["H"],
            "OddHome": [1.8],
            "OddDraw": [3.2],
            "OddAway": [4.5],
            "MaxHome": [1.9],
            "MaxDraw": [3.3],
            "MaxAway": [4.6],
            "Form3Home": [2],
            "Form5Home": [3],
            "Form3Away": [1],
            "Form5Away": [1],
        }
    ).to_csv(paths["kaggle_raw"], index=False)
    pd.DataFrame(
        {
            "Date": ["01/08/2018"],
            "Season": ["2018/2019"],
            "Home": ["America"],
            "Away": ["Tigres"],
            "HG": [2],
            "AG": [1],
            "Res": ["H"],
            "PSCH": [1.7],
            "PSCD": [3.4],
            "PSCA": [4.2],
        }
    ).to_csv(paths["football_data_odds"], index=False, encoding="utf-8-sig")
    competition = {
        "competitors": [
            {"homeAway": "home", "team": {"displayName": "America"}, "score": {"value": 2}},
            {"homeAway": "away", "team": {"displayName": "Tigres"}, "score": {"value": 1}},
        ],
        "venue": {"fullName": "Estadio Azteca"},
        "attendance": 50000,
        "status": {"type": {"completed": True}},
    }
    pd.DataFrame(
        {
            "date": ["2018-08-01T01:00:00Z"],
            "competitions": [[competition]],
            "season_type_name": ["Regular Season"],
            "season_year": [2018],
        }
    ).to_parquet(paths["espn_schedules"], index=False)

    master = build_master(force_rebuild=True)

    assert len(master) == 3
    assert master["btts"].tolist() == [1, 0, 1]
    assert master["over25"].tolist() == [0, 0, 1]
    assert master.iloc[-1]["venue"] == "Estadio Azteca"
    assert master.iloc[-1]["res_1x2"] == 1
    assert paths["master_parquet"].is_symlink()
    assert paths["master_csv"].exists()
    manifest = json.loads((tmp_path / "master_versions.json").read_text())
    assert manifest["versions"][-1]["rows"] == 3
