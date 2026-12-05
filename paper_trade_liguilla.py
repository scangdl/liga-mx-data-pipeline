#!/usr/bin/env python3
"""
paper_trade_liguilla.py — Paper trading separado para Liguilla (playoffs).

Bankroll, stakes y reglas independientes del trading regular.
Uso:
  python paper_trade_liguilla.py place    # coloca apuestas
  python paper_trade_liguilla.py settle   # liquida apuestas
  python paper_trade_liguilla.py status   # muestra bankroll actual
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from src.liga_mx.config import get_config, get_path, load_config
from team_names import canon_series

load_config()

DATA = get_path("data_dir")
PRED_DIR = get_path("predictions_dir")
MASTER_PARQUET = get_path("master_parquet")

LIGUILLA_PREDS = PRED_DIR / f"liguilla_apertura2026_{pd.Timestamp.now().strftime('%Y%m%d')}.csv"
PAPER_TRADES = PRED_DIR / "paper_trades_liguilla.csv"
PAPER_STATE = PRED_DIR / "paper_state_liguilla.json"

# Config LIGUILLA (diferente a regular)
BANKROLL0 = 500.0
KELLY_FRAC = 0.30
EDGE_MIN = 0.03
STAKE_CAP = 0.08
MAX_OPEN_BETS = 15

MARKETS = {
    "btts": {"target": "btts", "odds_col": "over_odds", "p_col": "p_btts", "bet_key": "btts"},
    "over25": {"target": "over25", "odds_col": "over_odds", "p_col": "p_over25", "bet_key": "over25"},
    "1x2_H": {"target": "res_1x2", "odds_col": "odd_h", "p_col": "p_H", "bet_key": "1x2_H"},
    "1x2_D": {"target": "res_1x2", "odds_col": "odd_d", "p_col": "p_D", "bet_key": "1x2_D"},
    "1x2_A": {"target": "res_1x2", "odds_col": "odd_a", "p_col": "p_A", "bet_key": "1x2_A"},
}

def log(msg):
    print(msg, flush=True)

def kelly_stake(p_model, odds, bankroll, frac=KELLY_FRAC, cap=STAKE_CAP):
    if odds <= 1.0 or p_model <= 0 or p_model >= 1:
        return 0.0
    b = odds - 1
    edge = p_model * odds - 1
    if edge <= 0:
        return 0.0
    kelly = frac * edge / b
    return min(max(kelly, 0.0), cap) * bankroll

def load_state():
    if PAPER_STATE.exists():
        with open(PAPER_STATE) as f:
            return json.load(f)
    return {"bankroll": BANKROLL0}

def save_state(state):
    with open(PAPER_STATE, "w") as f:
        json.dump(state, f, indent=2)

def load_trades():
    if PAPER_TRADES.exists():
        return pd.read_csv(PAPER_TRADES)
    cols = ["date","home","away","market","bet_key","p_model","odds","edge","stake","status","result","pnl","leg"]
    return pd.DataFrame(columns=cols)

def save_trades(df):
    df.to_csv(PAPER_TRADES, index=False, encoding="utf-8-sig", float_format="%.4f")

def place_bets():
    if not LIGUILLA_PREDS.exists():
        log(f"❌ No hay predicciones: {LIGUILLA_PREDS}")
        log("Ejecuta primero: python predict_liguilla.py")
        return

    preds = pd.read_csv(LIGUILLA_PREDS)
    state = load_state()
    trades = load_trades()
    bankroll = state["bankroll"]

    # Contar apuestas abiertas por mercado
    open_counts = trades[trades["status"] == "OPEN"]["market"].value_counts().to_dict()

    new_rows = []
    total_stake = 0

    for _, row in preds.iterrows():
        for market_key, mcfg in MARKETS.items():
            odds = row.get(mcfg["odds_col"])
            p_model = row.get(mcfg["p_col"])

            if pd.isna(odds) or pd.isna(p_model):
                continue

            edge = p_model * odds - 1
            if edge < EDGE_MIN:
                continue

            if open_counts.get(market_key, 0) >= MAX_OPEN_BETS:
                continue

            stake = kelly_stake(p_model, odds, bankroll)
            if stake <= 0:
                continue

            new_rows.append({
                "date": row["date"],
                "home": row["home"],
                "away": row["away"],
                "market": market_key,
                "bet_key": mcfg["bet_key"],
                "p_model": round(p_model, 4),
                "odds": round(odds, 4),
                "edge": round(edge, 4),
                "stake": round(stake, 2),
                "status": "OPEN",
                "result": "",
                "pnl": 0.0,
                "leg": row.get("leg", ""),
            })
            total_stake += stake
            open_counts[market_key] = open_counts.get(market_key, 0) + 1

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        trades = pd.concat([trades, new_df], ignore_index=True)
        save_trades(trades)
        log(f"✅ Colocadas {len(new_rows)} apuestas | Total stake: {total_stake:.2f} | Bankroll: {bankroll:.2f}")
        log(new_df[["date","home","away","market","p_model","odds","edge","stake"]].to_string(index=False))
    else:
        log("ℹ️ No hay apuestas con edge suficiente")

    # Resumen por mercado
    if len(trades) > 0:
        open_trades = trades[trades["status"] == "OPEN"]
        if len(open_trades) > 0:
            log(f"\n📊 Abiertas: {len(open_trades)} | Por mercado: {open_trades['market'].value_counts().to_dict()}")

def settle_bets():
    # Descargar resultados actualizados (football-data)
    import requests
    from io import StringIO

    log("Descargando resultados football-data.co.uk...")
    try:
        url = "https://football-data.co.uk/new/MEX.csv"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        df_fd = pd.read_csv(StringIO(resp.text), encoding="utf-8-sig")
    except Exception as e:
        log(f"❌ Error descargando: {e}")
        return

    # Normalizar columnas football-data
    df_fd = df_fd.rename(columns={
        "Date": "date", "Home": "home", "Away": "away",
        "HG": "hg", "AG": "ag", "Res": "res_1x2"
    })
    df_fd["date"] = pd.to_datetime(df_fd["date"], dayfirst=True, errors="coerce")
    df_fd = df_fd.dropna(subset=["date", "home", "away", "hg", "ag"])
    df_fd["hg"] = df_fd["hg"].astype(int)
    df_fd["ag"] = df_fd["ag"].astype(int)
    df_fd["btts"] = ((df_fd["hg"] > 0) & (df_fd["ag"] > 0)).astype(int)
    df_fd["over25"] = ((df_fd["hg"] + df_fd["ag"]) > 2.5).astype(int)
    df_fd["res_1x2"] = df_fd["res_1x2"].map({"H": 0, "D": 1, "A": 2})

    # Canonizar nombres de equipos football-data a master
    master_teams = set(pd.read_parquet(MASTER_PARQUET)["home"].unique())
    def canon_fd(name):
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

    df_fd["home"] = df_fd["home"].apply(canon_fd)
    df_fd["away"] = df_fd["away"].apply(canon_fd)

    # Cargar trades y estado
    trades = load_trades()
    state = load_state()
    bankroll = state["bankroll"]

    open_trades = trades[trades["status"] == "OPEN"].copy()
    if len(open_trades) == 0:
        log("ℹ️ No hay apuestas abiertas para liquidar")
        return

    settled = 0
    total_pnl = 0

    for idx, bet in open_trades.iterrows():
        # Match por fecha + equipos (canonizados)
        matches = df_fd[
            (df_fd["date"].dt.date == pd.to_datetime(bet["date"]).date()) &
            (df_fd["home"] == bet["home"]) &
            (df_fd["away"] == bet["away"])
        ]

        if len(matches) == 0:
            continue

        match = matches.iloc[0]
        result = None
        won = False

        if bet["market"] == "btts":
            result = int(match["btts"])
            won = (bet["p_model"] >= 0.5) == (result == 1)  # Simplificado: apostamos a BTTS=1
            # En realidad bet_key="btts" significa que apostamos a SÍ
            won = (result == 1)
        elif bet["market"] == "over25":
            result = int(match["over25"])
            won = (result == 1)
        elif bet["market"] in ("1x2_H", "1x2_D", "1x2_A"):
            result = int(match["res_1x2"])
            target = {"1x2_H": 0, "1x2_D": 1, "1x2_A": 2}[bet["market"]]
            won = (result == target)
        else:
            continue

        pnl = bet["stake"] * (bet["odds"] - 1) if won else -bet["stake"]
        bankroll += pnl
        total_pnl += pnl

        trades.loc[idx, "status"] = "SETTLED"
        trades.loc[idx, "result"] = "WON" if won else "LOST"
        trades.loc[idx, "pnl"] = round(pnl, 2)

        log(f"  {bet['date']} {bet['home']} vs {bet['away']} | {bet['market']} | "
            f"Real: {result} | {'✅ WON' if won else '❌ LOST'} | PnL: {pnl:+.2f}")
        settled += 1

    state["bankroll"] = round(bankroll, 2)
    save_state(state)
    save_trades(trades)

    log(f"\n✅ Liquidadas: {settled} | PnL total: {total_pnl:+.2f} | Bankroll: {bankroll:.2f}")

def status():
    state = load_state()
    trades = load_trades()
    bankroll = state["bankroll"]

    open_trades = trades[trades["status"] == "OPEN"]
    settled_trades = trades[trades["status"] == "SETTLED"]

    log(f"🏦 Bankroll LIGUILLA: {bankroll:.2f} (inicial: {BANKROLL0})")
    log(f"📊 Total apuestas: {len(trades)} | Abiertas: {len(open_trades)} | Liquidadas: {len(settled_trades)}")

    if len(settled_trades) > 0:
        won = settled_trades[settled_trades["result"] == "WON"]
        lost = settled_trades[settled_trades["result"] == "LOST"]
        total_pnl = settled_trades["pnl"].sum()
        log(f"   ✅ Ganadas: {len(won)} | ❌ Perdidas: {len(lost)} | PnL neto: {total_pnl:+.2f}")
        log(f"   Win rate: {len(won)/len(settled_trades)*100:.1f}% | ROI: {total_pnl/BANKROLL0*100:+.1f}%")

    if len(open_trades) > 0:
        log(f"\n📋 Abiertas ({len(open_trades)}):")
        log(open_trades[["date","home","away","market","p_model","odds","edge","stake","leg"]].to_string(index=False))

    # Por mercado
    if len(trades) > 0:
        log("\n📈 Por mercado:")
        for mkt in MARKETS.keys():
            mkt_trades = trades[trades["market"] == mkt]
            if len(mkt_trades) == 0:
                continue
            settled_m = mkt_trades[mkt_trades["status"] == "SETTLED"]
            open_m = mkt_trades[mkt_trades["status"] == "OPEN"]
            pnl = settled_m["pnl"].sum() if len(settled_m) > 0 else 0
            log(f"  {mkt}: {len(open_m)} abiertas | {len(settled_m)} liquidadas | PnL: {pnl:+.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Paper trading Liguilla")
    parser.add_argument("action", choices=["place", "settle", "status"], help="Acción")
    args = parser.parse_args()

    if args.action == "place":
        place_bets()
    elif args.action == "settle":
        settle_bets()
    elif args.action == "status":
        status()