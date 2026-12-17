"""Paso 2: Odds API robusta y predict/update sin crashes por odds vacías.

Sin red real: urlopen siempre está mockeado.
"""

from __future__ import annotations

import io
import json
import os
import time
import urllib.error
from types import SimpleNamespace

import pandas as pd
import pytest
import typer

from liga_mx.cli import commands
from liga_mx.data import sources


class JSONResponse:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status = status
        self.headers = {"x-requests-remaining": "99"}

    def read(self):
        return json.dumps(self.payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _event(over=2.0, under=1.8, home_price=1.8):
    return {
        "home_team": "Club America",
        "away_team": "Tigres UANL",
        "commence_time": "2026-12-10T02:00:00Z",
        "bookmakers": [
            {
                "markets": [
                    {
                        "key": "totals",
                        "outcomes": [
                            {"name": "Over", "point": 2.5, "price": over},
                            {"name": "Under", "point": 2.5, "price": under},
                        ],
                    },
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": "Club America", "price": home_price},
                            {"name": "Draw", "price": 3.4},
                            {"name": "Tigres UANL", "price": 4.2},
                        ],
                    },
                ]
            }
        ],
    }


@pytest.fixture()
def odds_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "test-key")
    paths = {
        "odds_api_jornada": tmp_path / "jornada.csv",
        "odds_history": tmp_path / "history.csv",
        "odds_api_snapshot": tmp_path / "snapshot.json",
    }
    monkeypatch.setattr(sources, "get_path", paths.__getitem__)
    return paths


def _http_error(code):
    return urllib.error.HTTPError(
        "https://example.invalid/odds", code, "error", {}, io.BytesIO(b"{}")
    )


def test_odds_api_sin_eventos_escribe_solo_header(odds_paths, monkeypatch):
    monkeypatch.setattr(sources.urllib.request, "urlopen", lambda *a, **k: JSONResponse([]))

    frame = sources.fetch_odds_api(
        output_path=odds_paths["odds_api_jornada"],
        history_path=odds_paths["odds_history"],
    )

    assert frame.empty
    assert list(frame.columns) == sources.ODDS_FIELDS
    on_disk = pd.read_csv(odds_paths["odds_api_jornada"])  # nunca EmptyDataError
    assert on_disk.empty
    assert list(on_disk.columns) == sources.ODDS_FIELDS


def test_odds_api_401_falla_claro_sin_reintentar(odds_paths, monkeypatch):
    calls = []

    def fake_urlopen(*args, **kwargs):
        calls.append(1)
        raise _http_error(401)

    monkeypatch.setattr(sources.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(sources.OddsApiError, match="401"):
        sources.fetch_odds_api(
            output_path=odds_paths["odds_api_jornada"],
            history_path=odds_paths["odds_history"],
        )
    assert len(calls) == 1
    assert not odds_paths["odds_api_jornada"].exists()


def test_odds_api_429_reintenta_y_luego_ok(odds_paths, monkeypatch):
    responses = [_http_error(429), JSONResponse([_event()])]

    def fake_urlopen(*args, **kwargs):
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(sources.urllib.request, "urlopen", fake_urlopen)

    frame = sources.fetch_odds_api(
        output_path=odds_paths["odds_api_jornada"],
        history_path=odds_paths["odds_history"],
    )

    assert len(frame) == 1
    assert frame.iloc[0]["over25_med"] == 2.0
    assert not responses


def test_odds_api_red_caida_agota_reintentos(odds_paths, monkeypatch):
    calls = []

    def fake_urlopen(*args, **kwargs):
        calls.append(1)
        raise urllib.error.URLError("sin red")

    monkeypatch.setattr(sources.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(sources.OddsApiError, match="3 intentos"):
        sources.fetch_odds_api(
            output_path=odds_paths["odds_api_jornada"],
            history_path=odds_paths["odds_history"],
        )
    assert len(calls) == 3


def test_odds_api_descarta_precios_y_filas_invalidas(odds_paths, monkeypatch):
    valido = _event(over=0.5, under=1.0, home_price="no-es-numero")
    invalido = _event(over=0.9, under=1.0, home_price=1.0)
    invalido["bookmakers"][0]["markets"][1]["outcomes"] = [
        {"name": "Club America", "price": 1.0},
        {"name": "Draw", "price": 0.5},
        {"name": "Tigres UANL", "price": None},
    ]
    monkeypatch.setattr(
        sources.urllib.request,
        "urlopen",
        lambda *a, **k: JSONResponse([valido, invalido]),
    )

    frame = sources.fetch_odds_api(
        output_path=odds_paths["odds_api_jornada"],
        history_path=odds_paths["odds_history"],
    )

    assert len(frame) == 1  # la fila sin ningún precio válido se descarta
    row = frame.iloc[0]
    assert row["over25_med"] == ""  # 0.5 no es cuota decimal válida
    assert row["under25_med"] == ""  # 1.0 tampoco (> 1.0 requerido)
    assert row["h2h_h_med"] == ""
    assert row["h2h_d_med"] == 3.4
    assert row["h2h_a_med"] == 4.2


def test_load_odds_frame_vacio_y_solo_header(tmp_path):
    vacio = tmp_path / "vacio.csv"
    vacio.write_text("", encoding="utf-8")
    assert commands._load_odds_frame(vacio) is None

    header = tmp_path / "header.csv"
    header.write_text(",".join(sources.ODDS_FIELDS) + "\n", encoding="utf-8")
    assert commands._load_odds_frame(header) is None

    assert commands._load_odds_frame(tmp_path / "no-existe.csv") is None


def _patch_predict(monkeypatch, tmp_path, odds_path):
    master = tmp_path / "master.parquet"
    pd.DataFrame({"date": ["2026-12-01"], "home": ["America"]}).to_parquet(master)
    paths = {
        "btts_model_v3": tmp_path / "model.pkl",
        "master_parquet": master,
        "odds_api_jornada": odds_path,
        "predictions_dir": tmp_path,
    }
    captured = {}

    class FakeModel:
        @classmethod
        def load(cls, path):
            return cls()

    def fake_predict_fixtures(market, fixtures, model, state, master_df, odds_frame=None):
        captured["odds_frame"] = odds_frame
        return pd.DataFrame()

    monkeypatch.setattr(commands, "_setup_config", lambda config=None: None)
    monkeypatch.setattr(commands, "BTTSModel", FakeModel)
    monkeypatch.setattr(commands, "build_state_for_inference", lambda path: object())
    monkeypatch.setattr(commands, "fetch_espn_fixtures", lambda: [])
    monkeypatch.setattr(commands, "get_path", paths.__getitem__)
    monkeypatch.setattr(commands, "predict_fixtures", fake_predict_fixtures)
    return captured


def test_predict_csv_vacio_y_sin_fixtures_exit_0(tmp_path, monkeypatch):
    odds_path = tmp_path / "jornada.csv"
    odds_path.write_text("", encoding="utf-8")  # el archivo que tumbó el run real
    captured = _patch_predict(monkeypatch, tmp_path, odds_path)

    result = commands.predict(config=None, market="btts", output=None)

    assert result.empty
    assert captured["odds_frame"] is None


def test_predict_solo_header_exit_0(tmp_path, monkeypatch):
    odds_path = tmp_path / "jornada.csv"
    odds_path.write_text(",".join(sources.ODDS_FIELDS) + "\n", encoding="utf-8")
    captured = _patch_predict(monkeypatch, tmp_path, odds_path)

    result = commands.predict(config=None, market="btts", output=None)

    assert result.empty
    assert captured["odds_frame"] is None


def test_update_odds_falla_marca_antiguedad_y_exit_2(tmp_path, monkeypatch, capsys):
    odds_path = tmp_path / "jornada.csv"
    odds_path.write_text("commence,home\n", encoding="utf-8")
    viejo = time.time() - 48 * 3600
    os.utime(odds_path, (viejo, viejo))
    built = []

    def fake_fetch_odds_api():
        raise sources.OddsApiError("Odds API HTTP 401", status=401)

    monkeypatch.setattr(commands, "_setup_config", lambda config=None: None)
    monkeypatch.setattr(commands, "download_football_data", lambda: None)
    monkeypatch.setattr(commands, "fetch_espn_fixtures", lambda: [])
    monkeypatch.setattr(commands, "fetch_odds_api", fake_fetch_odds_api)
    monkeypatch.setattr(commands, "get_path", lambda name: odds_path)
    monkeypatch.setattr(commands, "build_master", lambda force_rebuild=False: built.append(1))
    monkeypatch.setattr(
        commands,
        "get_config",
        lambda: SimpleNamespace(paths=SimpleNamespace(data_dir=tmp_path)),
    )
    monkeypatch.setattr(commands, "build_features_master", lambda path: pd.DataFrame({"x": [1]}))

    with pytest.raises(typer.Exit) as excinfo:
        commands.update(config=None, force=False)

    assert excinfo.value.exit_code == 2
    assert built == [1]  # master/features sí se reconstruyen
    out = capsys.readouterr().out
    assert "antigüedad" in out
    assert "48" in out
