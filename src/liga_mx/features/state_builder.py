"""StateBuilder — Single source of truth for pre-match features (no leakage).

Processes matches in chronological order, maintaining per-team state:
- Elo ratings (with home advantage, margin multiplier)
- Form (rolling windows: gf, ga, btts_rate, ppg)
- EWMA attack/defense by role (home/away)
- League goal averages (rolling)
- Tournament table (points, position, ppg)
- Head-to-head history
- Strength of Schedule (recent opponent Elo)
- Congestion (matches in last 14 days)
- Poisson lambdas (from EWMA)

Used by:
- make_features.py (batch feature generation)
- predict_jornada.py (inference)
- paper_trade.py (inference)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import poisson

from liga_mx.config import get_config, get_path

# ------------------------------------------------------------------
# Constants (from config)
# ------------------------------------------------------------------
_cfg = get_config()
K = _cfg.features.elo_k
HOME_ADV = _cfg.features.elo_home_advantage
ALPHA_EWMA = _cfg.features.ewma_alpha
LGF_WINDOW = _cfg.features.lgf_window


# ------------------------------------------------------------------
# xG Seasonal Features Loader
# ------------------------------------------------------------------
_XG_DF: pd.DataFrame | None = None


def _load_xg_seasonal() -> pd.DataFrame:
    """Load xG seasonal data from footystats_xg_2023_2025.csv."""
    global _XG_DF
    if _XG_DF is not None:
        return _XG_DF

    xg_path = get_path("data_dir") / "footystats_xg_2023_2025.csv"
    if not xg_path.exists():
        _log(f"xG data not found at {xg_path}, using empty DataFrame")
        _XG_DF = pd.DataFrame(
            columns=["season", "team", "xG_pg", "xGA_pg", "xGD_pg", "GF_pg", "GA_pg"]
        )
        return _XG_DF

    df = pd.read_csv(xg_path)
    # Normalize team names to match our canonical names
    from liga_mx.data.team_names import canon

    df["team_norm"] = df["team"].apply(canon)

    # Aggregate by season and team (in case of duplicates)
    df = (
        df.groupby(["season", "team_norm"])
        .agg(
            {
                "xG": "mean",
                "xGA": "mean",
                "xGD": "mean",
                "GF": "mean",
                "GA": "mean",
                "mp": "mean",
            }
        )
        .reset_index()
    )

    # Per-game rates
    df["xG_pg"] = df["xG"]
    df["xGA_pg"] = df["xGA"]
    df["xGD_pg"] = df["xGD"]
    df["GF_pg"] = df["GF"]
    df["GA_pg"] = df["GA"]

    _XG_DF = df
    _log(f"Loaded xG seasonal data: {len(df)} team-seasons ({df['season'].nunique()} seasons)")
    return _XG_DF


def _get_xg_features(season: str | int, team: str) -> tuple[float, float, float, float, float]:
    """Get xG features for a team in a given season.
    Returns: (xG_pg, xGA_pg, xGD_pg, GF_pg, GA_pg)"""
    xg_df = _load_xg_seasonal()
    if xg_df.empty:
        return float(np.nan), np.nan, np.nan, np.nan, np.nan

    # Normalize season format (e.g., "2023" -> "2023", "2023/2024" -> "2023")
    season_str = str(season)
    if "/" in season_str:
        season_str = season_str.split("/")[0]

    row = xg_df[(xg_df["season"] == season_str) & (xg_df["team_norm"] == team)]
    if row.empty:
        # Try fuzzy match on team
        for t in xg_df["team_norm"].unique():
            if t in team or team in t:
                row = xg_df[(xg_df["season"] == season_str) & (xg_df["team_norm"] == t)]
                if not row.empty:
                    break

    if row.empty:
        return float(np.nan), np.nan, np.nan, np.nan, np.nan

    r = row.iloc[0]
    return (
        float(r["xG_pg"]),
        float(r["xGA_pg"]),
        float(r["xGD_pg"]),
        float(r["GF_pg"]),
        float(r["GA_pg"]),
    )


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _log(msg: str) -> None:
    print(msg, flush=True)


def _american_to_decimal(ml: int | float | None) -> float | None:
    if ml is None:
        return None
    try:
        ml = int(ml)
    except (ValueError, TypeError):
        return None
    return ml / 100 + 1 if ml > 0 else 100 / (-ml) + 1


def _pick_odds(row: pd.Series, prefs: list[str]) -> float:
    for c in prefs:
        if c in row.index and pd.notna(row[c]):
            return float(row[c])
    return float(np.nan)


def _normalize_1x2(odd_h: float, odd_d: float, odd_a: float) -> tuple[float, float, float]:
    ih, idd, ia = 1 / odd_h, 1 / odd_d, 1 / odd_a
    s = ih + idd + ia
    return ih / s, idd / s, ia / s


# ------------------------------------------------------------------
# StateBuilder
# ------------------------------------------------------------------
class StateBuilder:
    """Builds pre-match features by processing matches chronologically."""

    def __init__(self, master: pd.DataFrame):
        """
        Args:
            master: DataFrame with columns:
                date, home, away, hs, as_, res_1x2, season, torneo, anio_torneo,
                odd_h, odd_d, odd_a, venue (optional)
        """
        self.master = master.sort_values("date").reset_index(drop=True)

        # Mutable state
        self.elo: dict[str, float] = {}
        self.last_match: dict[str, pd.Timestamp] = {}
        self.hist: dict[str, list[tuple]] = {}  # team -> [(gf, ga, btts, pts, role)]
        self.ewma: dict[str, dict[int, list[float | None]]] = {}  # team -> {role: [atk, def]}
        self.team_state: dict[str, dict[str, list]] = {}  # team -> {opp_elo: [], dates: []}
        self.tabla_torneo: dict[tuple, dict[str, list]] = {}  # tor_id -> {team: [pts, gf, ga, mp]}
        self.h2h: dict[tuple, list] = {}  # (teamA, teamB) -> [(gf_A, ga_A, btts, date)]
        self.lgf_home: list[float] = []
        self.lgf_away: list[float] = []

        self._current_tor_id: tuple | None = None

    # ---- Internal helpers ----
    def _get_elo(self, team: str) -> float:
        return self.elo.get(team, 1500.0)

    def _update_elo(self, home: str, away: str, hs: float, as_: float) -> None:
        eh, ea = self._get_elo(home), self._get_elo(away)
        exp_h = 1.0 / (1.0 + 10 ** (-((eh + HOME_ADV - ea) / 400.0)))
        if hs > as_:
            s = 1.0
        elif hs < as_:
            s = 0.0
        else:
            s = 0.5
        margen = abs(hs - as_)
        mult = 1.0 if margen <= 1 else (1.5 if margen == 2 else 1.75 + (margen - 3) * 0.125)
        delta = K * mult * (s - exp_h)
        self.elo[home] = eh + delta
        self.elo[away] = ea - delta

    def _roll_stats(self, team: str, n: int) -> tuple[float, float, float, float, float]:
        h = self.hist.get(team, [])
        if not h:
            return (np.nan, np.nan, np.nan, np.nan, np.nan)
        arr = np.array(h[-n:])
        gf = float(arr[:, 0].mean())
        ga = float(arr[:, 1].mean())
        bs = float(arr[:, 2].mean())
        pts = float(arr[:, 3].mean())
        return (gf, ga, bs, pts, float(len(arr)))

    def _ewma_get(self, team: str, role: int) -> tuple[float | None, float | None]:
        st = self.ewma.get(team, {}).get(role)
        if not st or st[0] is None or st[1] is None:
            return None, None
        return float(st[0]), float(st[1])

    def _sos(self, team: str) -> float:
        st = self.team_state.get(team)
        if st and st.get("opp_elo"):
            vals = [v for v in st["opp_elo"][-5:] if pd.notna(v)]
            return float(np.mean(vals)) if vals else float(np.nan)
        return float(np.nan)

    def _congestion(self, team: str, d: pd.Timestamp) -> int:
        st = self.team_state.get(team)
        if st and st.get("dates"):
            return sum(1 for x in st["dates"][-5:] if (d - x).days <= 14)
        return 0

    def _lam_features(self, home: str, away: str) -> tuple[float, float]:
        sh = self._ewma_get(home, 1)
        sa = self._ewma_get(away, 0)
        if not sh or not sa or sh[0] is None or sa[0] is None or sh[1] is None or sa[1] is None:
            return float(np.nan), np.nan
        ah, dh = float(sh[0]), float(sh[1])
        aa, da = float(sa[0]), float(sa[1])
        lgf_h = float(np.mean(self.lgf_home[-LGF_WINDOW:])) if self.lgf_home else 1.4
        lgf_a = float(np.mean(self.lgf_away[-LGF_WINDOW:])) if self.lgf_away else 1.15
        lam_h = (ah / lgf_h) * (da / lgf_h) * lgf_h
        lam_a = (aa / lgf_a) * (dh / lgf_a) * lgf_a
        return lam_h, lam_a

    def _table_pos(self, tor_id: tuple, team: str) -> tuple[float, float]:
        tabla = self.tabla_torneo.get(tor_id, {})
        th = tabla.get(team, [0, 0, 0, 0])
        # Legacy snapshots have only [pts, gf, ga]; retain their old PPG
        # interpretation rather than failing while a new state is rebuilt.
        matches_played = th[3] if len(th) > 3 else th[2]
        if matches_played == 0:
            return float(np.nan), np.nan
        pos = 1 + sum(1 for v in tabla.values() if v[0] > th[0])
        ppg = th[0] / max(1, matches_played)
        return float(pos), ppg

    def _h2h_features(self, home: str, away: str) -> tuple[float, float, float, int]:
        key = tuple(sorted([home, away]))
        prev = self.h2h.get(key, [])
        if not prev:
            return float(np.nan), np.nan, np.nan, 0
        h_home = home == key[0]
        btts_vals = [x[2] for x in prev[-6:]]
        gf_side = [x[0] if h_home else x[1] for x in prev[-6:]]
        ga_side = [x[1] if h_home else x[0] for x in prev[-6:]]
        return (
            float(np.mean(btts_vals)),
            float(np.mean(gf_side)),
            float(np.mean(ga_side)),
            len(prev[-6:]),
        )

    def _form_feats(self, team: str) -> dict[str, float]:
        n10 = self._roll_stats(team, 10)
        hh = [x for x in self.hist.get(team, []) if x[4] == 1]
        aa = [x for x in self.hist.get(team, []) if x[4] == 0]
        gf_hh = float(np.mean([x[0] for x in hh[-6:]])) if hh else np.nan
        ga_hh = float(np.mean([x[1] for x in hh[-6:]])) if hh else np.nan
        gf_aa = float(np.mean([x[0] for x in aa[-6:]])) if aa else np.nan
        ga_aa = float(np.mean([x[1] for x in aa[-6:]])) if aa else np.nan
        return {
            "gf10": n10[0],
            "ga10": n10[1],
            "btts_rate10": n10[2],
            "ppg10": n10[3],
            "gf_home_as_home": gf_hh,
            "ga_home_as_home": ga_hh,
            "gf_away_as_away": gf_aa,
            "ga_away_as_away": ga_aa,
        }

    # ---- Public API ----
    def process_match(self, row: pd.Series) -> dict[str, float]:
        """
        Process ONE match (chronological order) and return pre-match features.
        Updates internal state for subsequent matches.
        """
        h = str(row["home"])
        a = str(row["away"])
        d = pd.Timestamp(row["date"])
        hs = row["hs"] if pd.notna(row["hs"]) else np.nan
        as_ = row["as_"] if pd.notna(row["as_"]) else np.nan
        played = pd.notna(hs) and pd.notna(as_)

        # --- Season for xG features ---
        season_raw = row.get("anio_torneo") or row.get("season")
        season: str | int = 0  # default
        if season_raw is not None:
            season = season_raw
        elif hasattr(d, "year"):
            # Approximate season from date
            year = d.year
            month = d.month
            season = year if month >= 7 else year - 1

        # --- xG seasonal features ---
        xG_pg_h, xGA_pg_h, xGD_pg_h, GF_pg_h, GA_pg_h = _get_xg_features(season, h)
        xG_pg_a, xGA_pg_a, xGD_pg_a, GF_pg_a, GA_pg_a = _get_xg_features(season, a)

        # --- Elo pre-match ---
        eh = self._get_elo(h)
        ea = self._get_elo(a)
        elo_diff = eh - ea

        # --- Rest ---
        rh = (d - self.last_match[h]).days if h in self.last_match else np.nan
        ra = (d - self.last_match[a]).days if a in self.last_match else np.nan
        rest_diff = rh - ra if pd.notna(rh) and pd.notna(ra) else np.nan

        # --- Form ---
        ff_h = self._form_feats(h)
        ff_a = self._form_feats(a)

        # --- Lambdas ---
        lam_h, lam_a = self._lam_features(h, a)

        # --- Tournament table ---
        tor_id = (row.get("anio_torneo"), row.get("torneo"))
        pos_h, ppg_h = self._table_pos(tor_id, h)
        pos_a, ppg_a = self._table_pos(tor_id, a)

        # --- H2H ---
        h2h_btts, h2h_gf, h2h_ga, h2h_n = self._h2h_features(h, a)

        # --- SOS & Congestion ---
        sos_h = self._sos(h)
        sos_a = self._sos(a)
        cong_h = self._congestion(h, d)
        cong_a = self._congestion(a, d)

        # --- Implied odds (if available) ---
        imp_h = imp_d = imp_a = np.nan
        if all(c in row.index for c in ("odd_h", "odd_d", "odd_a")):
            if pd.notna(row["odd_h"]) and pd.notna(row["odd_d"]) and pd.notna(row["odd_a"]):
                imp_h, imp_d, imp_a = _normalize_1x2(
                    float(row["odd_h"]), float(row["odd_d"]), float(row["odd_a"])
                )

        # ==== BUILD PRE-MATCH FEATURES ====
        feats = {
            "elo_h": eh,
            "elo_a": ea,
            "elo_diff": elo_diff,
            "rest_h": rh,
            "rest_a": ra,
            "rest_diff": rest_diff,
            "gf10_h": ff_h["gf10"],
            "ga10_h": ff_h["ga10"],
            "btts_rate10_h": ff_h["btts_rate10"],
            "ppg10_h": ff_h["ppg10"],
            "gf10_a": ff_a["gf10"],
            "ga10_a": ff_a["ga10"],
            "btts_rate10_a": ff_a["btts_rate10"],
            "ppg10_a": ff_a["ppg10"],
            "gf_home_as_home": ff_h["gf_home_as_home"],
            "ga_home_as_home": ff_h["ga_home_as_home"],
            "gf_away_as_away": ff_a["gf_away_as_away"],
            "ga_away_as_away": ff_a["ga_away_as_away"],
            "imp_h": imp_h,
            "imp_d": imp_d,
            "imp_a": imp_a,
            # xG seasonal features
            "xG_pg_h": xG_pg_h,
            "xGA_pg_h": xGA_pg_h,
            "xGD_pg_h": xGD_pg_h,
            "GF_pg_h": GF_pg_h,
            "GA_pg_h": GA_pg_h,
            "xG_pg_a": xG_pg_a,
            "xGA_pg_a": xGA_pg_a,
            "xGD_pg_a": xGD_pg_a,
            "GF_pg_a": GF_pg_a,
            "GA_pg_a": GA_pg_a,
            # Extended
            "pos_table_h": pos_h,
            "pos_table_a": pos_a,
            "ppg_table_h": ppg_h,
            "ppg_table_a": ppg_a,
            "h2h_btts_rate": h2h_btts,
            "h2h_gf": h2h_gf,
            "h2h_ga": h2h_ga,
            "h2h_n": float(h2h_n),
            "sos_h": sos_h,
            "sos_a": sos_a,
            "cong_h": float(cong_h),
            "cong_a": float(cong_a),
            "lam_h": lam_h,
            "lam_a": lam_a,
        }

        # ==== UPDATE STATE (only if match played) ====
        if played:
            hs_f, as_f = float(hs), float(as_)

            # Elo
            self._update_elo(h, a, hs_f, as_f)

            # Last match date
            self.last_match[h] = self.last_match[a] = d

            # Points & BTTS
            pts_h = 3.0 if hs_f > as_f else (1.0 if hs_f == as_f else 0.0)
            pts_a = 3.0 - pts_h if pts_h in (0.0, 3.0) else 1.0
            btts_val = 1.0 if (hs_f > 0 and as_f > 0) else 0.0

            # History for form
            self.hist.setdefault(h, []).append((hs_f, as_f, btts_val, pts_h, 1))
            self.hist.setdefault(a, []).append((as_f, hs_f, btts_val, pts_a, 0))

            # EWMA
            for team, role, gf, ga in ((h, 1, hs_f, as_f), (a, 0, as_f, hs_f)):
                st = self.ewma.setdefault(team, {}).setdefault(role, [None, None])
                st[0] = gf if st[0] is None else ALPHA_EWMA * st[0] + (1 - ALPHA_EWMA) * gf
                st[1] = ga if st[1] is None else ALPHA_EWMA * st[1] + (1 - ALPHA_EWMA) * ga

            # League averages
            self.lgf_home.append(hs_f)
            self.lgf_away.append(as_f)

            # Tournament table
            if not hasattr(self, "_current_tor_id") or self._current_tor_id != tor_id:
                self.tabla_torneo[tor_id] = {}
                self._current_tor_id = tor_id
            tabla = self.tabla_torneo[tor_id]
            th = tabla.get(h, [0, 0, 0, 0])
            ta = tabla.get(a, [0, 0, 0, 0])
            for stats in (th, ta):
                if len(stats) == 3:
                    # Legacy snapshots cannot recover exact appearances; use
                    # the denominator previously used for PPG as the estimate.
                    stats.append(stats[2])
            th[0] += pts_h
            th[1] += hs_f
            th[2] += as_f
            th[3] += 1
            ta[0] += pts_a
            ta[1] += as_f
            ta[2] += hs_f
            ta[3] += 1
            tabla[h] = th
            tabla[a] = ta

            # H2H
            key = tuple(sorted([h, a]))
            k0_gf = hs_f if h == tuple(sorted([h, a]))[0] else as_f
            k1_gf = as_f if h == tuple(sorted([h, a]))[0] else hs_f
            self.h2h.setdefault(key, []).append((k0_gf, k1_gf, btts_val, row["date"]))

            # Team state for SOS/congestion
            for team, _gf, _ga, _pts, opp_elo in [
                (h, hs_f, as_f, pts_h, ea),
                (a, as_f, hs_f, pts_a, eh),
            ]:
                team_st = self.team_state.setdefault(team, {"opp_elo": [], "dates": []})
                team_st["opp_elo"].append(opp_elo if pd.notna(opp_elo) else np.nan)
                team_st["dates"].append(d)

        return feats

    def build_all(self) -> pd.DataFrame:
        """Process entire master chronologically, return DataFrame of features."""
        rows = []
        for _, row in self.master.iterrows():
            feats = self.process_match(row)
            rows.append(feats)
        return pd.DataFrame(rows, index=self.master.index)

    # ---- Inference utilities ----
    def get_current_state(self) -> dict[str, Any]:
        """Return snapshot of current state for inference."""
        lgf_h = float(np.mean(self.lgf_home[-LGF_WINDOW:])) if self.lgf_home else 1.4
        lgf_a = float(np.mean(self.lgf_away[-LGF_WINDOW:])) if self.lgf_away else 1.15
        return {
            "elo": self.elo.copy(),
            "last_match": dict(self.last_match.items()),
            "hist": {k: list(v) for k, v in self.hist.items()},
            "ewma": {k: {r: list(v) for r, v in v.items()} for k, v in self.ewma.items()},
            "team_state": {
                k: {"opp_elo": list(v["opp_elo"]), "dates": list(v["dates"])}
                for k, v in self.team_state.items()
            },
            "tabla_torneo": {
                k: {tk: list(tv) for tk, tv in v.items()} for k, v in self.tabla_torneo.items()
            },
            "h2h": {k: list(v) for k, v in self.h2h.items()},
            "lgf_h": lgf_h,
            "lgf_a": lgf_a,
            "current_tor_id": getattr(self, "_current_tor_id", None),
        }

    @classmethod
    def from_state(cls, master: pd.DataFrame, state: dict) -> StateBuilder:
        """Reconstruct StateBuilder from saved state (for inference)."""
        sb = cls(master.iloc[0:0])  # empty master for structure
        sb.elo = state["elo"]
        sb.last_match = {k: pd.Timestamp(v) for k, v in state["last_match"].items()}
        sb.hist = {k: list(v) for k, v in state["hist"].items()}
        sb.ewma = {k: {r: list(v) for r, v in v.items()} for k, v in state["ewma"].items()}
        sb.team_state = {
            k: {"opp_elo": list(v["opp_elo"]), "dates": [pd.Timestamp(x) for x in v["dates"]]}
            for k, v in state["team_state"].items()
        }
        sb.tabla_torneo = {
            k: {tk: list(tv) for tk, tv in v.items()} for k, v in state["tabla_torneo"].items()
        }
        sb.h2h = {k: list(v) for k, v in state["h2h"].items()}
        # Reconstruct lgf arrays (approximate with constant)
        lgf_h = state["lgf_h"]
        lgf_a = state["lgf_a"]
        if isinstance(lgf_h, float):
            sb.lgf_home = [lgf_h] * LGF_WINDOW
        else:
            sb.lgf_home = list(lgf_h)
        if isinstance(lgf_a, float):
            sb.lgf_away = [lgf_a] * LGF_WINDOW
        else:
            sb.lgf_away = list(lgf_a)
        sb._current_tor_id = state.get("current_tor_id")
        return sb


# ------------------------------------------------------------------
# High-level feature engineering
# ------------------------------------------------------------------
def build_features_master(master_path: Path) -> pd.DataFrame:
    """Full pipeline: load master, build features, return combined DataFrame."""
    master = pd.read_parquet(master_path).sort_values("date").reset_index(drop=True)

    # Compute implied odds from raw odds (pick best available)
    def _pick_odds(row: pd.Series, prefs: list[str]) -> float:
        for c in prefs:
            if c in row.index and pd.notna(row[c]):
                return float(row[c])
        return float(np.nan)

    def _normalize_1x2(odd_h: float, odd_d: float, odd_a: float) -> tuple[float, float, float]:
        ih, idd, ia = 1 / odd_h, 1 / odd_d, 1 / odd_a
        s = ih + idd + ia
        return ih / s, idd / s, ia / s

    pref_h = ["odd_h_psc", "odd_h_avg", "odd_h_kag", "odd_h_max", "odd_h_b365"]
    pref_d = ["odd_d_psc", "odd_d_avg", "odd_d_kag", "odd_d_max", "odd_d_b365"]
    pref_a = ["odd_a_psc", "odd_a_avg", "odd_a_kag", "odd_a_max", "odd_a_b365"]

    oh = master.apply(lambda r: _pick_odds(r, pref_h), axis=1)
    od = master.apply(lambda r: _pick_odds(r, pref_d), axis=1)
    oa = master.apply(lambda r: _pick_odds(r, pref_a), axis=1)

    mask = oh.notna() & od.notna() & oa.notna()
    inv_sum = 1 / oh + 1 / od + 1 / oa
    master["imp_h"] = np.where(mask, (1 / oh) / inv_sum, np.nan)
    master["imp_d"] = np.where(mask, (1 / od) / inv_sum, np.nan)
    master["imp_a"] = np.where(mask, (1 / oa) / inv_sum, np.nan)

    sb = StateBuilder(master)
    feats_df = sb.build_all()

    # Drop imp columns from feats_df to avoid duplicates with master
    imp_cols = ["imp_h", "imp_d", "imp_a"]
    feats_df = feats_df.drop(columns=[c for c in imp_cols if c in feats_df.columns])

    return pd.concat([master.reset_index(drop=True), feats_df], axis=1)


def build_state_for_inference(master_path: Path) -> dict:
    """Build final state from played matches for inference."""
    master = pd.read_parquet(master_path).sort_values("date").reset_index(drop=True)
    sb = StateBuilder(master)
    sb.build_all()
    return sb.get_current_state()


def poisson_btts_prob(lam_h: float, lam_a: float) -> float:
    """P(BTTS) under independent Poisson."""
    if pd.isna(lam_h) or pd.isna(lam_a):
        return float(np.nan)
    return float((1 - poisson.pmf(0, lam_h)) * (1 - poisson.pmf(0, lam_a)))


__all__ = [
    "StateBuilder",
    "build_features_master",
    "build_state_for_inference",
    "poisson_btts_prob",
    "_american_to_decimal",
    "_pick_odds",
    "_normalize_1x2",
    "_log",
    "K",
    "HOME_ADV",
    "ALPHA_EWMA",
    "LGF_WINDOW",
]
