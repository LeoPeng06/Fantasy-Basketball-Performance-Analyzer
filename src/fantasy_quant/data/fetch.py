"""Download regular-season player game logs and cache them as parquet.

Two interchangeable sources produce the same schema (COLUMNS):
  * nba_api   - stats.nba.com LeagueGameLog (one request per season)
  * nba_cdn   - official data.nba.com v2015 schedule + per-game box scores
Cache files are per season; delete a file to force a re-download.
"""
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import requests

from ..config import resolve

log = logging.getLogger(__name__)

COLUMNS = [
    "game_id", "game_date", "season", "team", "opp", "is_home", "player_id",
    "player_name", "minutes", "pts", "reb", "oreb", "ast", "stl", "blk", "tov",
    "fgm", "fga", "tpm", "tpa", "ftm", "fta",
]
CDN = "https://data.nba.com/data/10s/v2015/json/mobile_teams/nba"
LIVE_SCHEDULE = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2_1.json"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def cache_path(cfg, season):
    return resolve(cfg, cfg["data"]["raw_dir"]) / f"player_games_{season}.parquet"


def _get_json(url, retries=4):
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


# ---------------------------------------------------------------- nba_api
def fetch_season_nba_api(season):
    from nba_api.stats.endpoints import leaguegamelog

    df = leaguegamelog.LeagueGameLog(
        season=season, player_or_team_abbreviation="P",
        season_type_all_star="Regular Season", timeout=60,
    ).get_data_frames()[0]
    out = pd.DataFrame({
        "game_id": df["GAME_ID"].astype(str),
        "game_date": pd.to_datetime(df["GAME_DATE"]),
        "season": season,
        "team": df["TEAM_ABBREVIATION"],
        "opp": df["MATCHUP"].str.split().str[-1],
        "is_home": df["MATCHUP"].str.contains("vs.", regex=False),
        "player_id": df["PLAYER_ID"].astype(int),
        "player_name": df["PLAYER_NAME"],
        "minutes": pd.to_numeric(df["MIN"], errors="coerce"),
        "pts": df["PTS"], "reb": df["REB"], "oreb": df["OREB"], "ast": df["AST"],
        "stl": df["STL"], "blk": df["BLK"], "tov": df["TOV"],
        "fgm": df["FGM"], "fga": df["FGA"], "tpm": df["FG3M"], "tpa": df["FG3A"],
        "ftm": df["FTM"], "fta": df["FTA"],
    })
    return out


# ---------------------------------------------------------------- nba_cdn
def _season_year(season):
    return int(season[:4])


def _cdn_game_ids(season):
    sched = _get_json(f"{CDN}/{_season_year(season)}/league/00_full_schedule.json")
    games = []
    for month in sched["lscd"]:
        for g in month["mscd"]["g"]:
            # '002' prefix = regular season; stt Final = completed
            if g["gid"].startswith("002") and g.get("stt") == "Final":
                games.append((g["gid"], g["gdte"], g["h"]["ta"], g["v"]["ta"]))
    return games


def _cdn_game_rows(season, gid, gdate, home, away):
    d = _get_json(f"{CDN}/{_season_year(season)}/scores/gamedetail/{gid}_gamedetail.json")["g"]
    if "pstsg" not in d["hls"] or "pstsg" not in d["vls"]:
        return []  # postponed games stay on the schedule with no box score
    rows = []
    for side, team, opp, is_home in (("hls", home, away, True), ("vls", away, home, False)):
        for p in d[side]["pstsg"]:
            if p.get("totsec", 0) <= 0:
                continue
            rows.append({
                "game_id": gid, "game_date": gdate, "season": season, "team": team,
                "opp": opp, "is_home": is_home, "player_id": int(p["pid"]),
                "player_name": f"{p['fn']} {p['ln']}".strip(),
                "minutes": p["totsec"] / 60.0, "pts": p["pts"], "reb": p["reb"],
                "oreb": p["oreb"], "ast": p["ast"], "stl": p["stl"], "blk": p["blk"],
                "tov": p["tov"], "fgm": p["fgm"], "fga": p["fga"], "tpm": p["tpm"],
                "tpa": p["tpa"], "ftm": p["ftm"], "fta": p["fta"],
            })
    return rows


def fetch_season_cdn(season, workers=8):
    games = _cdn_game_ids(season)
    log.info("%s: %d completed regular-season games", season, len(games))
    rows = []
    with ThreadPoolExecutor(workers) as ex:
        futures = [ex.submit(_cdn_game_rows, season, *g) for g in games]
        for i, f in enumerate(futures):
            rows.extend(f.result())
            if (i + 1) % 200 == 0:
                log.info("%s: %d/%d games", season, i + 1, len(games))
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df


# ---------------------------------------------------------------- driver
def fetch_all(cfg, force=False):
    raw = resolve(cfg, cfg["data"]["raw_dir"])
    raw.mkdir(parents=True, exist_ok=True)
    meta_path = raw / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    source_pref = cfg["data"]["source"]
    api_ok = source_pref in ("auto", "nba_api")

    for season in cfg["data"]["seasons"]:
        path = cache_path(cfg, season)
        if path.exists() and not force:
            log.info("%s: cached at %s", season, path)
            continue
        df, used = None, None
        if api_ok:
            try:
                df, used = fetch_season_nba_api(season), "nba_api"
            except Exception as e:  # network blocks / schema changes
                if source_pref == "nba_api":
                    raise
                log.warning("nba_api failed (%s); using data.nba.com for remaining seasons", type(e).__name__)
                api_ok = False
        if df is None:
            df, used = fetch_season_cdn(season), "nba_cdn"
        df = df[COLUMNS].sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
        df.to_parquet(path, index=False)
        meta[season] = {
            "source": used, "rows": int(len(df)), "games": int(df["game_id"].nunique()),
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        meta_path.write_text(json.dumps(meta, indent=2))
        log.info("%s: %d rows via %s", season, len(df), used)


def load_player_games(cfg):
    frames = []
    for season in cfg["data"]["seasons"]:
        path = cache_path(cfg, season)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run `python -m fantasy_quant fetch`")
        frames.append(pd.read_parquet(path))
    df = pd.concat(frames, ignore_index=True)
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)


# ---------------------------------------------------------------- live season + schedule
def nba_date():
    return pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()


def live_season(cfg, date=None):
    configured = cfg["forward"]["live_season"]
    if configured != "auto":
        return configured
    date = nba_date() if date is None else pd.Timestamp(date)
    year = date.year - (date.month < 7)
    return f"{year}-{(year + 1) % 100:02d}"


def live_path(cfg, season=None):
    season = season or live_season(cfg)
    return resolve(cfg, cfg["data"]["raw_dir"]) / f"player_games_{season}_live.parquet"


def refresh_live(cfg):
    """Re-download the in-progress season (kept outside `data.seasons` so backtest results never change)."""
    season = live_season(cfg)
    try:
        df, used = fetch_season_nba_api(season), "nba_api"
    except Exception as e:
        log.warning("nba_api failed (%s); trying data.nba.com", type(e).__name__)
        df, used = fetch_season_cdn(season), "nba_cdn"
    path = live_path(cfg, season)
    if df.empty:
        raise ValueError(f"{season}: {used} returned no completed games; live cache unchanged")
    df = df[COLUMNS].sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
    if path.exists():
        old_ids = set(pd.read_parquet(path, columns=["game_id"])["game_id"])
        if not old_ids.issubset(df["game_id"]):
            raise ValueError(f"{season}: {used} omitted previously cached games; live cache unchanged")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        candidate = Path(temp) / path.name
        df.to_parquet(candidate, index=False)
        candidate.replace(path)
    log.info("%s live: %d rows, %d games via %s", season, len(df), df["game_id"].nunique(), used)
    return df


def load_all_games(cfg):
    """Backtest seasons plus separately cached live seasons, if present."""
    df = load_player_games(cfg)
    for lp in sorted(resolve(cfg, cfg["data"]["raw_dir"]).glob("player_games_*_live.parquet")):
        live = pd.read_parquet(lp)
        if live.empty:
            continue
        live["game_date"] = pd.to_datetime(live["game_date"])
        df = pd.concat([df[~df["season"].isin(live["season"])], live], ignore_index=True)
    return df.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)


def fetch_schedule(season):
    """Scheduled regular-season games with a verifiable UTC tip-off."""
    from nba_api.stats.endpoints.scheduleleaguev2 import ScheduleLeagueV2

    try:
        schedule = ScheduleLeagueV2(season=season, timeout=30).get_dict()
        return _scheduled_team_games(schedule, season)
    except Exception as exc:
        log.warning("nba_api schedule failed (%s); trying NBA static schedule", type(exc).__name__)
        return _scheduled_team_games(_get_json(LIVE_SCHEDULE), season)


def _scheduled_team_games(schedule, season):
    league = schedule["leagueSchedule"]
    if league["seasonYear"] != season:
        raise ValueError(f"Schedule is for {league['seasonYear']}, expected {season}")
    rows = []
    for day in league["gameDates"]:
        for g in day["games"]:
            if not g["gameId"].startswith("002") or g["gameStatus"] != 1:
                continue
            tipoff = pd.to_datetime(g.get("gameDateTimeUTC"), utc=True, errors="coerce")
            h, v = g["homeTeam"]["teamTricode"], g["awayTeam"]["teamTricode"]
            if pd.isna(tipoff) or not h or not v:
                continue
            date = tipoff.tz_convert("America/New_York").tz_localize(None).normalize()
            for team, opp, is_home in ((h, v, True), (v, h, False)):
                rows.append({"game_id": g["gameId"], "game_date": date, "tipoff_utc": tipoff, "season": season,
                             "team": team, "opp": opp, "is_home": is_home})
    return pd.DataFrame(rows, columns=["game_id", "game_date", "tipoff_utc", "season", "team", "opp", "is_home"])


def schedule_from_games(raw):
    """Team-game schedule implied by played games (used for replaying the forward test on cached data)."""
    return raw[["game_id", "game_date", "season", "team", "opp", "is_home"]].drop_duplicates().reset_index(drop=True)
