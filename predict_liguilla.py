#!/usr/bin/env python3
"""
predict_liguilla.py — Predicciones BTTS/Over25/1X2 para Liguilla (playoffs).

Usa modelos entrenados + features de temporada regular + flags de playoff.
Salida: predictions/liguilla_<torneo>_<fecha>.csv
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).parent))
from src.liga_mx.config import get_config, get_path, load_config
from src.liga_mx.features import build_state_for_inference, add_advanced_features
from team_names import canon_series

load_config()

DATA = get_path("data_dir")
PRED_DIR = get_path("predictions_dir")
PRED_DIR.mkdir(exist_ok=True)

MASTER_PARQUET = get_path("master_parquet")
ESP_FIXTURES = get_path("espn_fixtures")
ODDS_API_JORNADA = get_path("odds_api_jornada")

BTTS_MODEL = get_path("btts_model_v3")
OVER25_MODEL = get_path("over25_model")
MODEL_1X2 = get_path("model_1x2")

def log(msg):
    print(msg, flush=True)

def load_bundle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def ensemble_predict(bundle, Xs):
    """Predict with BTTS ensemble (XGB + LR + optional LGB + Platt)."""
    xgb_model = bundle["xgb_model"]
    lr_model = bundle.get("lr_model")
    lgb_model = bundle.get("lgb_model")
    weights = bundle["ensemble_weights"]
    platt = bundle.get("platt_calibration")

    p_xgb = xgb_model.predict_proba(Xs)[:, 1]
    p = weights["xgb"] * p_xgb
    if lr_model is not None and "lr" in weights:
        p += weights["lr"] * lr_model.predict_proba(Xs)[:, 1]
    if lgb_model is not None and "lgb" in weights:
        p += weights["lgb"] * lgb_model.predict_proba(Xs)[:, 1]
    if platt is not None:
        p = platt.predict_proba(p.reshape(-1, 1))[:, 1]
    return p

def main():
    # 1. Cargar modelos
    btts_bundle = load_bundle(BTTS_MODEL)
    over25_bundle = load_bundle(OVER25_MODEL)
    one_x_two_bundle = load_bundle(MODEL_1X2)

    log(f"BTTS: {btts_bundle.get('version', 'v2')} | Over25: {over25_bundle.get('version', 'v1')} | 1X2: {one_x_two_bundle.get('version', 'v1')}")

    # 2. Estado para inference (features de temporada regular)
    state = build_state_for_inference(MASTER_PARQUET)
    master_all = pd.read_parquet(MASTER_PARQUET).sort_values("date")

    # Reconstruir helpers desde estado
    elo = state["elo"]
    last_match = {k: v for k, v in state["last_match"].items()}
    hist = {k: list(v) for k, v in state["hist"].items()}
    ewma = {k: {r: list(v) for r, v in v.items()} for k, v in state["ewma"].items()}
    team_state = {k: {"opp_elo": list(v["opp_elo"]), "dates": list(v["dates"])} for k, v in state["team_state"].items()}
    tabla_torneo = {k: {tk: list(tv) for tk, tv in v.items()} for k, v in state["tabla_torneo"].items()}
    h2h = {k: list(v) for k, v in state["h2h"].items()}
    lgf_h = float(state["lgf_h"]) if isinstance(state["lgf_h"], (int, float)) else float(np.mean(state["lgf_h"]))
    lgf_a = float(state["lgf_a"]) if isinstance(state["lgf_a"], (int, float)) else float(np.mean(state["lgf_a"]))
    current_tor_id = state.get("current_tor_id")

    master_teams = set(master_all["home"].unique())

    def canon_team_espn(name):
        try:
            c = canon_series(pd.Series([str(name)]))[0]
            if c in master_teams:
                return c
            stripped = str(c).strip().lower()
            for suf in (" fc", " uanl", " unam"):
                if stripped.endswith(suf):
                    c2 = canon_series(pd.Series([stripped[:-len(suf)]]))[0]
                    if c2 in master_teams:
                        return c2
            return c
        except Exception:
            return str(name)

    # 3. Cargar odds API
    h2h_odds = {}
    if ODDS_API_JORNADA.exists():
        ou_df = pd.read_csv(ODDS_API_JORNADA)
        for _, r in ou_df.iterrows():
            try:
                d = pd.to_datetime(r["commence"], utc=True).tz_convert("America/Mexico_City").tz_localize(None).normalize()
            except Exception:
                continue
            h2h_odds[(d, str(r["home"]), str(r["away"]))] = {
                "odd_h": r.get("h2h_h_med"), "odd_d": r.get("h2h_d_med"),
                "odd_a": r.get("h2h_a_med"), "over": r.get("over25_med")
            }

    # 4. Cargar fixtures ESPN (solo playoffs)
    with open(ESP_FIXTURES) as f:
        fixtures = json.load(f)

    # Filtrar solo Liguilla (state=pre, hay odds, son los 8 partidos)
    playoff_fixtures = [fx for fx in fixtures if fx.get("state") == "pre" and fx.get("home")]
    log(f"Fixtures Liguilla: {len(playoff_fixtures)}")

    # Helpers
    def form_features(team):
        h = hist.get(team, [])
        n = len(h)
        return {
            "gf10": np.mean([x[0] for x in h[-10:]]) if n else np.nan,
            "ga10": np.mean([x[1] for x in h[-10:]]) if n else np.nan,
            "btts_rate10": np.mean([x[2] for x in h[-10:]]) if n else np.nan,
            "ppg10": np.mean([x[3] for x in h[-10:]]) if n else np.nan,
        }

    def lam_features(home, away):
        sh = ewma.get(home, {}).get(1)
        sa = ewma.get(away, {}).get(0)
        if not sh or not sa or sh[0] is None or sa[0] is None:
            return np.nan, np.nan
        ah, dh = sh
        aa, da = sa
        lam_h = (ah / lgf_h) * (da / lgf_h) * lgf_h
        lam_a = (aa / lgf_a) * (dh / lgf_a) * lgf_a
        return lam_h, lam_a

    def table_pos(team):
        th = tabla_torneo.get(team)
        if not th or th[2] == 0:
            return (np.nan, np.nan)
        pos = 1 + sum(1 for v in tabla_torneo.values() if v[0] > th[0])
        return (pos, th[0] / th[2])

    def h2h_features(h, a):
        key = tuple(sorted([h, a]))
        prev = h2h.get(key, [])
        if not prev:
            return (np.nan, np.nan, np.nan, 0)
        h_home = h == key[0]
        gf_side = [x[0] if h_home else x[1] for x in prev[-6:]]
        ga_side = [x[1] if h_home else x[0] for x in prev[-6:]]
        return (float(np.mean([x[2] for x in prev[-6:]])),
                float(np.mean(gf_side)), float(np.mean(ga_side)), len(prev[-6:]))

    def sos_cong(team, d):
        st = team_state.get(team)
        sos = float(np.mean(st["opp_elo"][-5:])) if st and st.get("opp_elo") else np.nan
        cong = sum(1 for x in st["dates"][-5:] if (d - x).days <= 14) if st and st.get("dates") else 0
        return sos, cong

    def american_to_decimal(ml):
        if ml is None:
            return None
        try:
            ml = int(ml)
        except (ValueError, TypeError):
            return None
        return ml / 100 + 1 if ml > 0 else 100 / (-ml) + 1

    # 5. Build feature rows para cada fixture
    rows = []
    for fx in playoff_fixtures:
        home = canon_team_espn(fx["home"])
        away = canon_team_espn(fx["away"])
        d_local = pd.to_datetime(fx["date"], utc=True).tz_convert("America/Mexico_City").tz_localize(None).normalize()

        fh = form_features(home)
        fa = form_features(away)
        lam_h, lam_a = lam_features(home, away)
        pos_h, ppg_h = table_pos(home)
        pos_a, ppg_a = table_pos(away)
        h2h_btts, h2h_gf, h2h_ga, h2h_n = h2h_features(home, away)
        sos_h, cong_h = sos_cong(home, d_local)
        sos_a, cong_a = sos_cong(away, d_local)

        hhome = [y for y in hist.get(home, []) if y[4] == 1][-6:]
        aaway = [y for y in hist.get(away, []) if y[4] == 0][-6:]

        # Odds 1X2
        odd_h = odd_d = odd_a = np.nan
        has_odds = 0
        for (d_ou, h_ou, a_ou), oo in h2h_odds.items():
            if d_ou == d_local and canon_team_espn(h_ou) == home and canon_team_espn(a_ou) == away:
                vals = [oo["odd_h"], oo["odd_d"], oo["odd_a"]]
                if all(pd.notna(v) and float(v) > 1.01 for v in vals):
                    ih, idd, ia = 1 / float(oo["odd_h"]), 1 / float(oo["odd_d"]), 1 / float(oo["odd_a"])
                    s = ih + idd + ia
                    odd_h, odd_d, odd_a = ih / s, idd / s, ia / s
                    has_odds = 1
                break
        if np.isnan(odd_h):
            dh = american_to_decimal(fx.get("ml_home"))
            dd = american_to_decimal(fx.get("draw_ml"))
            da = american_to_decimal(fx.get("ml_away"))
            vals = [dh, dd, da]
            if all(v is not None for v in vals):
                ih, idd, ia = 1 / dh, 1 / dd, 1 / da
                s = ih + idd + ia
                odd_h, odd_d, odd_a = ih / s, idd / s, ia / s
                has_odds = 1

        # Over 2.5 odds
        over_odds = np.nan
        for (d_ou, h_ou, a_ou), oo in h2h_odds.items():
            if d_ou == d_local and canon_team_espn(h_ou) == home and canon_team_espn(a_ou) == away:
                if pd.notna(oo.get("over")) and float(oo["over"]) > 1.01:
                    over_odds = float(oo["over"])
                break
        if np.isnan(over_odds):
            ov = american_to_decimal(fx.get("over_ml"))
            if ov is not None:
                over_odds = ov

        rows.append({
            "date": d_local,
            "home": home, "away": away,
            "espn_home": fx["home"], "espn_away": fx["away"],
            "elo_h": elo.get(home, 1500.0), "elo_a": elo.get(away, 1500.0),
            "rest_h": (d_local - last_match[home]).days if home in last_match else np.nan,
            "rest_a": (d_local - last_match[away]).days if away in last_match else np.nan,
            "gf10_h": fh["gf10"], "ga10_h": fa["ga10"],
            "btts_rate10_h": fh["btts_rate10"], "ppg10_h": fh["ppg10"],
            "gf10_a": fa["gf10"], "ga10_a": fa["ga10"],
            "btts_rate10_a": fa["btts_rate10"], "ppg10_a": fa["ppg10"],
            "gf_home_as_home": np.mean([x[0] for x in hhome]) if hhome else np.nan,
            "ga_home_as_home": np.mean([x[1] for x in hhome]) if hhome else np.nan,
            "gf_away_as_away": np.mean([x[0] for x in aaway]) if aaway else np.nan,
            "ga_away_as_away": np.mean([x[1] for x in aaway]) if aaway else np.nan,
            "imp_h": odd_h, "imp_d": odd_d, "imp_a": odd_a,
            "pos_table_h": pos_h, "pos_table_a": pos_a,
            "ppg_table_h": ppg_h, "ppg_table_a": ppg_a,
            "h2h_btts_rate": h2h_btts, "h2h_gf": h2h_gf, "h2h_ga": h2h_ga, "h2h_n": h2h_n,
            "sos_h": sos_h, "sos_a": sos_a,
            "cong_h": cong_h, "cong_a": cong_a,
            "lam_h": lam_h, "lam_a": lam_a,
            "ou_line": fx.get("line"),
            "odd_h": odd_h, "odd_d": odd_d, "odd_a": odd_a,
            "over_odds": over_odds,
            "has_odds": has_odds,
            "is_playoff": 1,
            "leg": "ida" if d_local <= pd.Timestamp("2026-11-27") else "vuelta",
        })

    X = pd.DataFrame(rows)
    X["elo_diff"] = X["elo_h"] - X["elo_a"]
    X["rest_diff"] = X["rest_h"] - X["rest_a"]
    X["p_btts_poisson"] = np.where(
        X["lam_h"].notna() & X["lam_a"].notna(),
        (1 - poisson.pmf(0, X["lam_h"].fillna(0))) * (1 - poisson.pmf(0, X["lam_a"].fillna(0))),
        np.nan,
    )

    # Advanced features (must match training)
    X = add_advanced_features(X)

    # 6. Predicciones BTTS
    FEATS_BTTS = btts_bundle["features"]
    means_btts = pd.Series(btts_bundle["impute_means"])
    scaler_btts = btts_bundle["scaler"]
    Xf_btts = X[FEATS_BTTS].fillna(means_btts)
    Xs_btts = scaler_btts.transform(Xf_btts) if scaler_btts is not None else Xf_btts.values
    X["p_btts"] = ensemble_predict(btts_bundle, Xs_btts)
    X["fair_odds_btts"] = 1 / X["p_btts"]
    X["edge_btts"] = np.where(X["over_odds"].notna(), X["p_btts"] * X["over_odds"] - 1, np.nan)

    # 7. Predicciones Over 2.5
    FEATS_O25 = over25_bundle["features"]
    means_o25 = pd.Series(over25_bundle["impute_means"])
    scaler_o25 = over25_bundle["scaler"]
    Xf_o25 = X[FEATS_O25].fillna(means_o25)
    Xs_o25 = scaler_o25.transform(Xf_o25) if scaler_o25 is not None else Xf_o25.values
    X["p_over25"] = over25_bundle["model"].predict_proba(Xs_o25)[:, 1]
    X["fair_odds_over25"] = 1 / X["p_over25"]
    X["edge_over25"] = np.where(X["over_odds"].notna(), X["p_over25"] * X["over_odds"] - 1, np.nan)

    # 8. Predicciones 1X2
    FEATS_1X2 = one_x_two_bundle["features"]
    means_1x2 = pd.Series(one_x_two_bundle["impute_means"])
    scaler_1x2 = one_x_two_bundle["scaler"]
    Xf_1x2 = X[FEATS_1X2].fillna(means_1x2)
    Xs_1x2 = scaler_1x2.transform(Xf_1x2) if scaler_1x2 is not None else Xf_1x2.values
    p_1x2 = one_x_two_bundle["model"].predict_proba(Xs_1x2)
    X["p_H"] = p_1x2[:, 0]
    X["p_D"] = p_1x2[:, 1]
    X["p_A"] = p_1x2[:, 2]
    # Fair odds 1X2
    X["fair_H"] = 1 / X["p_H"]
    X["fair_D"] = 1 / X["p_D"]
    X["fair_A"] = 1 / X["p_A"]
    # Edge 1X2 (usar odds API si hay)
    X["edge_H"] = np.where(X["odd_h"].notna(), X["p_H"] * X["odd_h"] - 1, np.nan)
    X["edge_D"] = np.where(X["odd_d"].notna(), X["p_D"] * X["odd_d"] - 1, np.nan)
    X["edge_A"] = np.where(X["odd_a"].notna(), X["p_A"] * X["odd_a"] - 1, np.nan)

    # 9. Output
    out_cols = [
        "date", "home", "away", "leg", "is_playoff",
        "p_btts", "fair_odds_btts", "over_odds", "edge_btts", "p_btts_poisson", "lam_h", "lam_a",
        "p_over25", "fair_odds_over25", "edge_over25",
        "p_H", "p_D", "p_A", "fair_H", "fair_D", "fair_A",
        "odd_h", "odd_d", "odd_a", "edge_H", "edge_D", "edge_A",
        "elo_h", "elo_a", "rest_h", "rest_a",
        "pos_table_h", "pos_table_a", "ppg_table_h", "ppg_table_a",
    ]
    out = X[out_cols].copy()
    out = out.sort_values(["date", "home"])

    # Filename
    torneo = "apertura2026"
    out_path = PRED_DIR / f"liguilla_{torneo}_{pd.Timestamp.now().strftime('%Y%m%d')}.csv"
    out.to_csv(out_path, index=False, encoding="utf-8-sig", float_format="%.4f")
    log(f"\nGuardado: {out_path}")

    # Print pretty
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    log("\n" + "=" * 120)
    log(f"PREDICCIONES LIGUILLA {torneo.upper()}")
    log("=" * 120)
    log(out[["date", "home", "away", "leg", "p_btts", "over_odds", "edge_btts",
             "p_over25", "edge_over25", "p_H", "p_D", "p_A", "edge_H", "edge_D", "edge_A"]]
        .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    log("\nNotas:")
    log("- p_btts: ensemble XGB+LR+Platt | p_over25: XGB | p_H/p_D/p_A: XGB multiclase")
    log("- fair_odds = 1/p (sin margen) | edge = p*odds - 1 (con odds API/DraftKings)")
    log("- Features base: temporada regular (Elo, forma, tabla, H2H, Poisson, SOS, congestión)")
    log("- Flags: is_playoff=1, leg=ida/vuelta (para análisis posterior)")
    log("- Modelo NO entrenado con datos de playoffs → usar con precaución")

if __name__ == "__main__":
    main()