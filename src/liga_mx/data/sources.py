"""Data source fetchers for Liga MX Pipeline."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import structlog
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from liga_mx.config import get_config, get_env, get_path
from liga_mx.data.team_names import canon_series

log = structlog.get_logger(__name__)


# ------------------------------------------------------------------
# Football-Data.co.uk
# ------------------------------------------------------------------
def download_football_data(output_path: Path | None = None) -> pd.DataFrame:
    """Download current season data from football-data.co.uk."""
    cfg = get_config()
    url = (
        cfg.data_sources.football_data.base_url + cfg.data_sources.football_data.current_season_path
    )
    ua = cfg.data_sources.football_data.user_agent

    if output_path is None:
        output_path = get_path("football_data_odds")

    _log(f"Downloading football-data from {url}")
    subprocess.run(
        [
            "curl",
            "-sL",
            "-o",
            str(output_path),
            "-H",
            f"User-Agent: {ua}",
            url,
        ],
        check=True,
    )

    df = pd.read_csv(
        output_path, encoding=cfg.data_sources.football_data.encoding, low_memory=False
    )
    df = df.rename(columns={"ï»¿Country": "Country"})
    df["date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df["home"] = canon_series(df["Home"])
    df["away"] = canon_series(df["Away"])
    df = df.rename(
        columns={
            "HG": "hs",
            "AG": "as_",
            "Res": "res_1x2",
            "PSCH": "odd_h_psc",
            "PSCD": "odd_d_psc",
            "PSCA": "odd_a_psc",
            "MaxCH": "odd_h_max",
            "MaxCD": "odd_d_max",
            "MaxCA": "odd_a_max",
            "AvgCH": "odd_h_avg",
            "AvgCD": "odd_d_avg",
            "AvgCA": "odd_a_avg",
            "BFECH": "odd_h_bfe",
            "BFECD": "odd_d_bfe",
            "BFECA": "odd_a_bfe",
            "B365CH": "odd_h_b365",
            "B365CD": "odd_d_b365",
            "B365CA": "odd_a_b365",
        }
    )
    odd_cols = [c for c in df.columns if c.startswith("odd_")]
    df = df[["date", "Season", "home", "away", "hs", "as_", "res_1x2"] + odd_cols]
    _log(f"Downloaded: {len(df)} rows, {df['date'].min().date()} -> {df['date'].max().date()}")
    return df


# ------------------------------------------------------------------
# API-Football (api-football.com / api-sports.io)
# ------------------------------------------------------------------
def fetch_api_football_odds(
    output_path: Path | None = None,
    seasons: list[int] | None = None,
) -> pd.DataFrame:
    """Fetch odds from API-Football (api-sports.io) for Liga MX.

    Requires API_FOOTBALL_KEY in .env
    """
    api_key = get_env("API_FOOTBALL_KEY")
    if not api_key:
        raise ValueError("API_FOOTBALL_KEY not set in .env")

    if output_path is None:
        output_path = get_path("data_dir") / "api_football_odds.parquet"

    LEAGUE_ID = 262  # Liga MX in API-Football
    BOOKMAKER_ID = 8  # Bet365 (reliable, wide history)

    if seasons is None:
        seasons = [2018, 2019, 2020, 2021, 2022, 2023, 2024]

    cache_dir = get_path("data_dir") / "api_cache"
    cache_dir.mkdir(exist_ok=True)

    def api_get(endpoint: str, params: dict) -> dict:
        url = f"https://v3.football.api-sports.io/{endpoint}"
        headers = {"x-apisports-key": api_key}
        cache_file = (
            cache_dir / f"{endpoint.replace('/', '_')}_{hash(frozenset(params.items()))}.json"
        )

        if cache_file.exists():
            with open(cache_file) as f:
                cached: dict = json.load(f)
                return cached

        resp = requests.get(url, headers=headers, params=params, timeout=30)
        if resp.status_code == 429:
            _log("  Rate limit hit — waiting 60s...")
            time.sleep(60)
            return api_get(endpoint, params)
        resp.raise_for_status()
        data: dict = resp.json()

        with open(cache_file, "w") as f:
            json.dump(data, f)
        return data

    all_rows = []
    for season in seasons:
        _log(f"  Fetching API-Football odds {season}/{season + 1}...")
        params = {"league": LEAGUE_ID, "season": season, "bookmaker": BOOKMAKER_ID}
        data = api_get("odds", params)

        for fixture in data.get("response", []):
            fix = fixture["fixture"]
            teams = fixture["teams"]
            goals = fixture["goals"]
            bookmakers = fixture.get("bookmakers", [])

            if not bookmakers:
                continue
            bm = bookmakers[0]  # Bet365
            bets = {b["name"]: b["values"] for b in bm.get("bets", [])}
            match_winner = bets.get("Match Winner", [])
            if len(match_winner) < 3:
                continue

            odds_map = {v["value"]: float(v["odd"]) for v in match_winner}

            # Over/Under 2.5
            ou_bets = bets.get("Over/Under 2.5", [])
            over_odds = under_odds = None
            for o in ou_bets:
                if o["value"] == "Over 2.5":
                    over_odds = float(o["odd"])
                elif o["value"] == "Under 2.5":
                    under_odds = float(o["odd"])

            all_rows.append(
                {
                    "fixture_id": fix["id"],
                    "date": pd.to_datetime(fix["date"]).tz_convert(None),
                    "home_team": teams["home"]["name"],
                    "away_team": teams["away"]["name"],
                    "home_score": goals["home"],
                    "away_score": goals["away"],
                    "odds_home": odds_map.get("Home"),
                    "odds_draw": odds_map.get("Draw"),
                    "odds_away": odds_map.get("Away"),
                    "odds_over25": over_odds,
                    "odds_under25": under_odds,
                    "status": fix["status"]["short"],
                    "season": f"{season}/{season + 1}",
                    "source": "api-football",
                }
            )

        time.sleep(6.1)  # Rate limiting

    df = pd.DataFrame(all_rows)
    if df.empty:
        _log("  No data from API-Football")
        return df

    # Normalize team names
    from liga_mx.data.team_names import canon

    df["home"] = df["home_team"].apply(canon)
    df["away"] = df["away_team"].apply(canon)

    # Add implied probabilities
    for prefix in ["home", "draw", "away"]:
        df[f"imp_{prefix}"] = 1 / df[f"odds_{prefix}"]
    df["overround"] = df["imp_home"] + df["imp_draw"] + df["imp_away"] - 1

    # Result code
    df["res_1x2"] = df.apply(
        lambda r: (
            1
            if r["home_score"] > r["away_score"]
            else (0 if r["home_score"] == r["away_score"] else -1)
            if pd.notna(r["home_score"])
            else None
        ),
        axis=1,
    )

    # Save
    df.to_parquet(output_path, index=False)
    _log(f"  Saved {len(df)} API-Football odds to {output_path}")
    return df


# ------------------------------------------------------------------
# ESPN Fixtures
# ------------------------------------------------------------------
def fetch_espn_fixtures(
    lookahead_days: int | None = None, output_path: Path | None = None
) -> list[dict]:
    """Fetch upcoming fixtures from ESPN public API."""
    cfg = get_config()
    if lookahead_days is None:
        lookahead_days = cfg.data_sources.espn.lookahead_days

    base = cfg.data_sources.espn.base_url
    ua = cfg.data_sources.espn.user_agent
    timeout = cfg.data_sources.espn.timeout_seconds

    if output_path is None:
        output_path = get_path("espn_fixtures")

    today = datetime.now(timezone.utc).date()
    out = []

    for i in range(lookahead_days + 1):
        day = today + timedelta(days=i)
        ds = day.strftime("%Y%m%d")
        url = f"{base}?dates={ds}"

        try:
            req = urllib.request.Request(url, headers={"User-Agent": ua})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.loads(r.read().decode())
        except Exception as e:
            _log(f"  {ds} error: {e}")
            continue

        for ev in d.get("events", []):
            c = ev["competitions"][0]
            teams = {}
            for t in c.get("competitors", []):
                teams[t["homeAway"]] = t["team"]["displayName"]

            odds = [x for x in (c.get("odds") or []) if x]
            o = odds[0] if odds else {}
            prov = (o.get("provider") or {}).get("name")

            tot = o.get("total") or {}
            over = tot.get("over") or {}
            under = tot.get("under") or {}
            over_ml = (over.get("close") or {}).get("odds") or (over.get("open") or {}).get("odds")
            under_ml = (under.get("close") or {}).get("odds") or (under.get("open") or {}).get(
                "odds"
            )
            draw_ml = (o.get("drawOdds") or {}).get("moneyLine")

            out.append(
                {
                    "id": ev["id"],
                    "date": ev["date"],
                    "home": teams.get("home"),
                    "away": teams.get("away"),
                    "state": c["status"]["type"]["state"],
                    "line": o.get("overUnder"),
                    "over_ml": over_ml,
                    "under_ml": under_ml,
                    "ml_home": (o.get("homeTeamOdds") or {}).get("moneyLine"),
                    "ml_away": (o.get("awayTeamOdds") or {}).get("moneyLine"),
                    "draw_ml": draw_ml,
                    "provider": prov,
                }
            )

    # Deduplicate by event id
    seen = set()
    dedup = []
    for fx in out:
        if fx["id"] in seen:
            continue
        seen.add(fx["id"])
        dedup.append(fx)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dedup, f, ensure_ascii=False, indent=1)

    _log(f"Saved {len(dedup)} fixtures to {output_path}")
    return dedup


# ------------------------------------------------------------------
# Sportmonks API (sportmonks.com)
# ------------------------------------------------------------------
def fetch_sportmonks_odds(
    output_path: Path | None = None,
    seasons: list[int] | None = None,
) -> pd.DataFrame:
    """Fetch odds and BTTS data from Sportmonks API for Liga MX.

    Requires SPORTMONKS_TOKEN in .env
    """
    api_key = get_env("SPORTMONKS_TOKEN")
    if not api_key:
        raise ValueError("SPORTMONKS_TOKEN not set in .env")

    cfg = get_config()
    base_url = cfg.data_sources.sportmonks.base_url

    if output_path is None:
        output_path = get_path("data_dir") / "sportmonks_odds.parquet"

    # Liga MX league_id in Sportmonks

    if seasons is None:
        seasons = [2018, 2019, 2020, 2021, 2022, 2023, 2024]

    cache_dir = get_path("data_dir") / "sportmonks_cache"
    cache_dir.mkdir(exist_ok=True)

    def api_get(endpoint: str, params: dict) -> dict:
        url = f"{base_url}/{endpoint}"
        headers = {"Authorization": f"Bearer {api_key}"}
        cache_file = (
            cache_dir / f"{endpoint.replace('/', '_')}_{hash(frozenset(params.items()))}.json"
        )

        if cache_file.exists():
            with open(cache_file) as f:
                cached: dict = json.load(f)
                return cached

        resp = requests.get(url, headers=headers, params=params, timeout=30)
        if resp.status_code == 429:
            _log("  Rate limit hit — waiting 60s...")
            time.sleep(60)
            return api_get(endpoint, params)
        resp.raise_for_status()
        data: dict = resp.json()

        with open(cache_file, "w") as f:
            json.dump(data, f)
        return data

    # Find Liga MX league_id
    _log("  Finding Liga MX league_id...")
    leagues_data = api_get("leagues", {"filter[country]": "Mexico"})
    liga_mx_id = None
    for league in leagues_data.get("data", []):
        if "liga mx" in league.get("name", "").lower():
            liga_mx_id = league["id"]
            break

    if not liga_mx_id:
        _log("  Could not find Liga MX in Sportmonks, using default ID 144")
        liga_mx_id = 144
    else:
        _log(f"  Found Liga MX ID: {liga_mx_id}")

    all_rows = []
    for season in seasons:
        _log(f"  Fetching Sportmonks odds {season}/{season + 1}...")
        params = {
            "filter[league]": liga_mx_id,
            "filter[season]": season,
            "include": "predictions,odds,participants",
            "per_page": 500,
        }
        data = api_get("fixtures", params)

        for fixture in data.get("data", []):
            fix = fixture
            participants = fixture.get("participants", [])
            scores = fixture.get("scores", [])

            home_team = participants[0].get("name") if participants else None
            away_team = participants[1].get("name") if len(participants) > 1 else None
            home_score = scores[0].get("score") if scores else None
            away_score = scores[1].get("score") if len(scores) > 1 else None

            # Predictions (BTTS)
            btts_yes_prob = btts_no_prob = None
            predictions = fixture.get("predictions", [])
            for pred in predictions:
                if pred.get("type") == "btts":
                    btts_yes_prob = pred.get("predictions", {}).get("yes")
                    btts_no_prob = pred.get("predictions", {}).get("no")

            # Odds (prefer Bet365)
            odds_1x2 = {}
            odds_btts = {}
            odds_ou = {}
            for odd in fixture.get("odds", []):
                bookmaker_name = odd.get("bookmaker", {}).get("name", "")
                if "bet365" in bookmaker_name.lower() or "pinnacle" in bookmaker_name.lower():
                    for market in odd.get("markets", []):
                        if market.get("name") == "Match Winner":
                            for outcome in market.get("outcomes", []):
                                if outcome.get("name") == "Home":
                                    odds_1x2["home"] = outcome.get("odds")
                                elif outcome.get("name") == "Draw":
                                    odds_1x2["draw"] = outcome.get("odds")
                                elif outcome.get("name") == "Away":
                                    odds_1x2["away"] = outcome.get("odds")
                        elif market.get("name") == "Both Teams To Score":
                            for outcome in market.get("outcomes", []):
                                if outcome.get("name") == "Yes":
                                    odds_btts["yes"] = outcome.get("odds")
                                elif outcome.get("name") == "No":
                                    odds_btts["no"] = outcome.get("odds")
                        elif market.get("name") == "Over/Under":
                            for outcome in market.get("outcomes", []):
                                if outcome.get("name") == "Over 2.5":
                                    odds_ou["over"] = outcome.get("odds")
                                elif outcome.get("name") == "Under 2.5":
                                    odds_ou["under"] = outcome.get("odds")

            all_rows.append(
                {
                    "fixture_id": fix.get("id"),
                    "date": pd.to_datetime(fix.get("starting_at"), utc=True).tz_convert(None),
                    "home_team": home_team,
                    "away_team": away_team,
                    "home_score": home_score,
                    "away_score": away_score,
                    "odds_home": odds_1x2.get("home"),
                    "odds_draw": odds_1x2.get("draw"),
                    "odds_away": odds_1x2.get("away"),
                    "odds_btts_yes": odds_btts.get("yes"),
                    "odds_btts_no": odds_btts.get("no"),
                    "odds_over25": odds_ou.get("over"),
                    "odds_under25": odds_ou.get("under"),
                    "btts_yes_prob": btts_yes_prob,
                    "btts_no_prob": btts_no_prob,
                    "status": fix.get("status", {}).get("short"),
                    "season": f"{season}/{season + 1}",
                    "source": "sportmonks",
                }
            )

        time.sleep(1.1)  # Rate limiting (1000 req/min on paid plans)

    df = pd.DataFrame(all_rows)
    if df.empty:
        _log("  No data from Sportmonks")
        return df

    # Normalize team names
    from liga_mx.data.team_names import canon

    df["home"] = df["home_team"].apply(canon)
    df["away"] = df["away_team"].apply(canon)

    # Add implied probabilities
    for prefix in ["home", "draw", "away"]:
        if f"odds_{prefix}" in df.columns:
            df[f"imp_{prefix}"] = 1 / df[f"odds_{prefix}"]
    if all(f"odds_{p}" in df.columns for p in ["home", "draw", "away"]):
        df["overround"] = df["imp_home"] + df["imp_draw"] + df["imp_away"] - 1

    # Result code
    df["res_1x2"] = df.apply(
        lambda r: (
            1
            if r["home_score"] > r["away_score"]
            else (0 if r["home_score"] == r["away_score"] else -1)
            if pd.notna(r["home_score"])
            else None
        ),
        axis=1,
    )

    # Save
    df.to_parquet(output_path, index=False)
    _log(f"  Saved {len(df)} Sportmonks odds to {output_path}")
    return df


# ------------------------------------------------------------------
# Odds API (the-odds-api.com)
# ------------------------------------------------------------------
ODDS_FIELDS = [
    "commence",
    "home",
    "away",
    "n_books_ou",
    "ou_line",
    "over25_med",
    "under25_med",
    "ou_margin",
    "h2h_h_med",
    "h2h_d_med",
    "h2h_a_med",
]


class OddsApiError(RuntimeError):
    """Odds API failed in a way the caller must not ignore."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class _TransientOddsError(Exception):
    """Retryable Odds API failure (429, 5xx or network)."""


def _median(prices: list[float]) -> float:
    s = sorted(prices)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def _valid_price(value: Any) -> float | None:
    """Return the price as float only when it is a usable decimal odd (> 1.0)."""
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    return price if math.isfinite(price) and price > 1.0 else None


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    retry=retry_if_exception_type(_TransientOddsError),
    reraise=True,
)
def _fetch_odds_events(req: urllib.request.Request, timeout: float) -> list[Any]:
    """GET Odds API events; retry only transient failures, fail clearly otherwise."""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status = r.status
            payload = json.loads(r.read().decode())
            headers = dict(r.headers)
    except urllib.error.HTTPError as e:
        if e.code == 429 or e.code >= 500:
            raise _TransientOddsError(f"HTTP {e.code}") from e
        raise OddsApiError(
            f"Odds API HTTP {e.code} (revisa ODDS_API_KEY/cuota); no se reintenta",
            status=e.code,
        ) from e
    except urllib.error.URLError as e:
        raise _TransientOddsError(f"red: {e.reason}") from e

    _log(f"Odds API: status={status}, remaining={headers.get('x-requests-remaining')}")
    if status != 200:
        if status == 429 or status >= 500:
            raise _TransientOddsError(f"HTTP {status}")
        raise OddsApiError(f"Odds API HTTP {status}", status=status)
    if not isinstance(payload, list):
        raise OddsApiError(f"Odds API devolvió un payload inesperado: {str(payload)[:200]}")
    return payload


def fetch_odds_api(
    output_path: Path | None = None, history_path: Path | None = None
) -> pd.DataFrame:
    """Fetch odds from the-odds-api.com for Liga MX."""
    cfg = get_config()
    api_key = get_env("ODDS_API_KEY")
    if not api_key:
        raise ValueError("ODDS_API_KEY not set in .env")

    base = cfg.data_sources.odds_api.base_url
    sport = cfg.data_sources.odds_api.sport
    regions = cfg.data_sources.odds_api.regions
    markets = cfg.data_sources.odds_api.markets
    odds_format = cfg.data_sources.odds_api.odds_format
    timeout = cfg.data_sources.odds_api.timeout_seconds

    if output_path is None:
        output_path = get_path("odds_api_jornada")
    if history_path is None:
        history_path = get_path("odds_history")

    # 1) Fetch events + odds
    params = {
        "apiKey": api_key,
        "regions": regions,
        "markets": markets,
        "oddsFormat": odds_format,
    }
    url = f"{base}/sports/{sport}/odds"
    qs = "&".join(f"{k}={v}" for k, v in params.items())
    req = urllib.request.Request(f"{url}?{qs}", headers={"User-Agent": "futbolmx/1.0"})

    try:
        events = _fetch_odds_events(req, timeout)
    except _TransientOddsError as e:
        raise OddsApiError(
            f"Odds API no respondió tras 3 intentos ({e}); no se escriben odds nuevas"
        ) from e

    # Save snapshot
    snapshot = {"fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "events": events}
    snapshot_path = get_path("odds_api_snapshot")
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    with open(snapshot_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=1)

    if not events:
        _log("Odds API: 0 eventos (sin jornada próxima); CSV queda solo con header")

    # 2) Flatten to rows, dropping invalid prices and rows without any valid price
    rows: list[dict[str, Any]] = []
    discarded = 0
    for ev in events:
        if not isinstance(ev, dict):
            discarded += 1
            continue
        h, a = ev.get("home_team"), ev.get("away_team")
        if not h or not a or not ev.get("commence_time"):
            discarded += 1
            continue
        ou_o: list[float] = []
        ou_u: list[float] = []
        h2h_h: list[float] = []
        h2h_d: list[float] = []
        h2h_a: list[float] = []
        line = None

        for bm in ev.get("bookmakers", []):
            for m in bm.get("markets", []):
                for o in m.get("outcomes", []):
                    price = _valid_price(o.get("price"))
                    if price is None:
                        discarded += 1
                        continue
                    if m.get("key") == "totals" and o.get("point") == 2.5:
                        line = 2.5
                        (ou_o if o.get("name") == "Over" else ou_u).append(price)
                    elif m.get("key") == "h2h":
                        if o.get("name") == h:
                            h2h_h.append(price)
                        elif o.get("name") == a:
                            h2h_a.append(price)
                        elif str(o.get("name", "")).lower() == "draw":
                            h2h_d.append(price)

        if not (ou_o or ou_u or h2h_h or h2h_d or h2h_a):
            discarded += 1
            continue
        rows.append(
            {
                "commence": ev["commence_time"],
                "home": h,
                "away": a,
                "n_books_ou": len(ou_o),
                "ou_line": line,
                "over25_med": round(_median(ou_o), 3) if ou_o else "",
                "under25_med": round(_median(ou_u), 3) if ou_u else "",
                "ou_margin": round(1 / _median(ou_o) + 1 / _median(ou_u) - 1, 4)
                if ou_o and ou_u
                else "",
                "h2h_h_med": round(_median(h2h_h), 3) if h2h_h else "",
                "h2h_d_med": round(_median(h2h_d), 3) if h2h_d else "",
                "h2h_a_med": round(_median(h2h_a), 3) if h2h_a else "",
            }
        )
    if discarded:
        _log(f"Odds API: {discarded} precio(s)/fila(s) inválidos descartados")

    # 3) Save CSV for jornada (header always, even with 0 rows: never an empty file)
    out_csv = output_path
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ODDS_FIELDS)
        w.writeheader()
        w.writerows(rows)

    # 4) Append to history for CLV
    hist_fields = [
        "fetched_at",
        "commence",
        "home",
        "away",
        "ou_line",
        "over25_med",
        "under25_med",
        "h2h_h_med",
        "h2h_d_med",
        "h2h_a_med",
    ]
    history_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not history_path.exists()
    with open(history_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=hist_fields)
        if new_file:
            w.writeheader()
        for r in rows:
            if r.get("ou_line") and r.get("over25_med"):
                w.writerow(
                    {k: r.get(k, "") for k in hist_fields} | {"fetched_at": snapshot["fetched_at"]}
                )

    _log(f"Saved {len(rows)} odds to {out_csv}")
    return pd.DataFrame(rows, columns=ODDS_FIELDS)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _log(msg: str) -> None:
    print(msg, flush=True)


__all__ = [
    "ODDS_FIELDS",
    "OddsApiError",
    "download_football_data",
    "fetch_api_football_odds",
    "fetch_sportmonks_odds",
    "fetch_espn_fixtures",
    "fetch_odds_api",
]
