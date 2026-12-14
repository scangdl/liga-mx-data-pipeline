"""Shared pre-match inference for upcoming ESPN fixtures."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from liga_mx.data.team_names import canon
from liga_mx.features import (
    StateBuilder,
    _american_to_decimal,
    add_advanced_features,
    poisson_btts_prob,
)


def _fixture_date(fixture: dict[str, Any]) -> pd.Timestamp:
    return (
        pd.to_datetime(fixture["date"], utc=True)
        .tz_convert("America/Mexico_City")
        .tz_localize(None)
        .normalize()
    )


def _moneyline_odds(fixture: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
    return (
        _american_to_decimal(fixture.get("ml_home")),
        _american_to_decimal(fixture.get("draw_ml")),
        _american_to_decimal(fixture.get("ml_away")),
    )


def predict_fixtures(
    market: str,
    fixtures: list[dict[str, Any]],
    model: Any,
    state: dict[str, Any],
    master: pd.DataFrame,
    odds_frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build pre-match features and predict upcoming fixtures for one market."""
    if market not in {"btts", "over25", "1x2"}:
        raise ValueError(f"Unknown market: {market}")

    odds_lookup = {}
    if odds_frame is not None and not odds_frame.empty:
        for row in odds_frame.to_dict("records"):
            try:
                date = (
                    pd.to_datetime(row["commence"], utc=True)
                    .tz_convert("America/Mexico_City")
                    .tz_localize(None)
                    .normalize()
                )
                prices = tuple(float(row[key]) for key in ("h2h_h_med", "h2h_d_med", "h2h_a_med"))
                if all(price > 1.01 for price in prices):
                    key = (date, str(canon(str(row["home"]))), str(canon(str(row["away"]))))
                    odds_lookup[key] = prices
            except (KeyError, TypeError, ValueError):
                continue

    rows = []
    for fixture in fixtures:
        if fixture.get("state") != "pre" or not fixture.get("home") or not fixture.get("away"):
            continue
        home = str(canon(str(fixture["home"])))
        away = str(canon(str(fixture["away"])))
        date = _fixture_date(fixture)
        odd_h, odd_d, odd_a = odds_lookup.get((date, home, away), _moneyline_odds(fixture))
        torneo = state.get("current_tor_id")
        if torneo and len(torneo) == 2:
            anio_torneo, torneo_nombre = torneo
        else:
            latest = master.sort_values("date").iloc[-1]
            anio_torneo = latest.get("anio_torneo", date.year)
            torneo_nombre = latest.get("torneo", "Apertura" if date.month >= 7 else "Clausura")

        builder = StateBuilder.from_state(master.iloc[0:0], state)
        features: dict[str, Any] = dict(
            builder.process_match(
                pd.Series(
                    {
                        "date": date,
                        "home": home,
                        "away": away,
                        "hs": np.nan,
                        "as_": np.nan,
                        "res_1x2": None,
                        "odd_h": odd_h,
                        "odd_d": odd_d,
                        "odd_a": odd_a,
                        "torneo": torneo_nombre,
                        "anio_torneo": anio_torneo,
                    }
                )
            )
        )
        features.update(
            {
                "date": date,
                "home": home,
                "away": away,
                "fixture_id": fixture.get("id"),
                "odd_h": odd_h,
                "odd_d": odd_d,
                "odd_a": odd_a,
            }
        )
        rows.append(features)

    if not rows:
        return pd.DataFrame()

    frame = add_advanced_features(pd.DataFrame(rows))
    probabilities = model.predict_proba(frame)
    if market == "1x2":
        probabilities = np.asarray(probabilities)
        if probabilities.ndim != 2 or probabilities.shape[1] != 3:
            raise ValueError("1X2 model must return three probabilities per fixture")
        frame["p_H"] = probabilities[:, 0]
        frame["p_D"] = probabilities[:, 1]
        frame["p_A"] = probabilities[:, 2]
        frame["prediction"] = probabilities.argmax(axis=1)
        frame["prediction"] = frame["prediction"].map({0: "H", 1: "D", 2: "A"})
        for outcome in ("H", "D", "A"):
            frame[f"fair_odds_{outcome}"] = 1.0 / frame[f"p_{outcome}"].clip(lower=1e-9)
    else:
        probability_column = "p_btts" if market == "btts" else "p_over25"
        frame[probability_column] = np.asarray(probabilities, dtype=float)
        frame["fair_odds"] = 1.0 / frame[probability_column].clip(lower=1e-9)
        if market == "btts":
            frame["p_btts_poisson"] = frame.apply(
                lambda row: poisson_btts_prob(row["lam_h"], row["lam_a"]), axis=1
            )

    return frame.sort_values(["date", "home", "away"]).reset_index(drop=True)


__all__ = ["predict_fixtures"]
