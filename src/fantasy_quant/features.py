"""Point-in-time feature construction.

Every feature for a player-game is a function of (a) that player's played games with a date
strictly before this game, (b) the team/opponent's earlier games, and (c) schedule facts known
before tip-off (date, home/away, rest). Player state is computed once on the played-games
sequence ("post-game state") and attached to each panel row with a strict as-of join, so a
row only ever sees games dated before it. tests/test_no_leakage.py enforces this by
corrupting every outcome from a cutoff date onward and asserting features are unchanged.
"""
import numpy as np
import pandas as pd

from . import STATS

LEAGUE_DEFAULT_REST = 7.0
TARGETS = STATS + ["minutes"]
AVAIL_FEATURES = [
    "play_rate5", "play_rate10", "play_rate20", "miss_streak", "days_since_prev", "team_rest",
    "team_b2b", "opp_rest_days", "is_home", "starter_rate10", "min_roll10", "min_ewm3", "min_ewm8",
    "min_std10", "n_prior", "games_szn", "n_panel_prior",
]


def _lvl0(out, index):
    return out.reset_index(level=0, drop=True).reindex(index)


def team_game_table(panel):
    """One row per team-game with totals (played rows only), possessions and opponent totals."""
    sums = STATS + ["oreb", "tpa", "minutes"]
    played = panel[panel["played"] == 1.0]
    totals = played.groupby(["game_id", "team"], as_index=False)[sums].sum()
    tg = panel[["game_id", "game_date", "season", "team", "opp", "is_home"]].drop_duplicates().merge(
        totals, on=["game_id", "team"], how="left")
    tg["poss"] = tg["fga"] + 0.44 * tg["fta"] - tg["oreb"] + tg["tov"]
    opp = tg[["game_id", "team", "poss", "minutes"] + STATS].rename(
        columns={"team": "opp", "poss": "opp_poss", "minutes": "opp_minutes", **{s: f"opp_{s}" for s in STATS}}
    )
    tg = tg.merge(opp, on=["game_id", "opp"], how="left")
    game_min = tg["minutes"] / 5.0
    tg["pace"] = 48.0 * (tg["poss"] + tg["opp_poss"]) / 2.0 / game_min.replace(0, np.nan)
    for s in STATS:
        # what this team ALLOWS: opponent production per 100 opponent possessions
        tg[f"allowed_{s}"] = 100.0 * tg[f"opp_{s}"] / tg["opp_poss"].replace(0, np.nan)
    return tg.sort_values(["season", "team", "game_date", "game_id"]).reset_index(drop=True)


def team_context(tg, min_games):
    """Prior-only team features per team-game: rest, pace, relative allowed rates."""
    tg = tg.copy()
    g = tg.groupby("team")
    rest = (tg["game_date"] - g["game_date"].shift(1)).dt.days
    tg["rest_days"] = rest.fillna(LEAGUE_DEFAULT_REST).clip(upper=LEAGUE_DEFAULT_REST)
    tg["b2b"] = (rest == 1).astype(int)

    metrics = ["pace"] + [f"allowed_{s}" for s in STATS]
    valid = tg["pace"].notna().astype(float)
    filled = tg[metrics].fillna(0.0)
    gs_f = filled.groupby([tg["season"], tg["team"]])
    cum = gs_f.cumsum() - filled
    n = valid.groupby([tg["season"], tg["team"]]).cumsum() - valid
    team_mean = cum.div(n.replace(0, np.nan), axis=0)
    team_mean[n < min_games] = np.nan

    # League mean over games on strictly earlier dates (same season).
    vf = filled.mul(valid, axis=0)
    daily_sum = vf.groupby([tg["season"], tg["game_date"]]).sum()
    daily_cnt = valid.groupby([tg["season"], tg["game_date"]]).sum()
    cs = daily_sum.groupby(level=0).cumsum().groupby(level=0).shift(1)
    cc = daily_cnt.groupby(level=0).cumsum().groupby(level=0).shift(1)
    league_mean = cs.div(cc.replace(0, np.nan), axis=0).reset_index()
    lm = tg[["season", "game_date"]].merge(league_mean, on=["season", "game_date"], how="left")
    lm.index = tg.index

    out = tg[["game_id", "team", "rest_days", "b2b"]].copy()
    out["pace_prior"] = team_mean["pace"]
    for s in STATS:
        out[f"allowed_rel_{s}"] = team_mean[f"allowed_{s}"] / lm[f"allowed_{s}"]
    out["pace_rel"] = team_mean["pace"] / lm["pace"]
    return out


def _post_state(pf, halflives, windows):
    """Player state AFTER each played game (includes that game). pf is sorted by player, date."""
    pid = pf["player_id"]
    cols = TARGETS
    st = {}
    for h in halflives:
        e = _lvl0(pf.groupby(pid)[cols].ewm(halflife=h).mean(), pf.index)
        for c in cols:
            st[f"ewm{h}_{c}"] = e[c]
    for w in windows:
        r = pf.groupby(pid)[cols].rolling(w, min_periods=1)
        s = _lvl0(r.sum(), pf.index)
        for c in cols:
            st[f"rsum{w}_{c}"] = s[c]
        st[f"rcnt{w}"] = _lvl0(r["minutes"].count(), pf.index)
    szn = pf.groupby([pid, pf["season"]])
    cs = szn[cols].cumsum()
    for c in cols:
        st[f"ssum_{c}"] = cs[c]
    st["sn"] = szn.cumcount() + 1
    ca = pf.groupby(pid)[cols].cumsum()
    for c in cols:
        st[f"asum_{c}"] = ca[c]
    st["an"] = pf.groupby(pid).cumcount() + 1
    st["min_std10"] = _lvl0(pf.groupby(pid)["minutes"].rolling(10, min_periods=3).std(), pf.index)
    st["starter_rate10"] = _lvl0(pf.groupby(pid)["top5_min"].rolling(10, min_periods=1).mean(), pf.index)
    out = pd.DataFrame(st)
    out["state_date"] = pf["game_date"]
    out["state_season"] = pf["season"]
    return out


def _attach(panel, state, pf):
    left = panel[["player_id", "game_date"]].copy()
    left["_i"] = left.index
    right = pd.concat([pf[["player_id", "game_date"]], state], axis=1).sort_values("game_date")
    m = pd.merge_asof(left.sort_values("game_date"), right, on="game_date", by="player_id",
                      allow_exact_matches=False, direction="backward")
    m = m.sort_values("_i").set_index("_i")
    m.index.name = None
    return m.drop(columns=["player_id", "game_date"])


def _availability_features(panel):
    keys = ["player_id", "game_date"]
    # One observation per player-day, including when a transfer creates two rows that day.
    daily = panel.dropna(subset=["played"]).groupby(keys, as_index=False)["played"].max()
    pid, pl = daily["player_id"], daily["played"]
    for w in (5, 10, 20):
        daily[f"play_rate{w}"] = _lvl0(pl.groupby(pid).rolling(w, min_periods=1).mean(), daily.index)
    pos = daily.groupby("player_id").cumcount() + 1
    last_play = pos.where(pl == 1).groupby(pid).ffill()
    daily["miss_streak"] = pos - last_play.fillna(0)
    daily["n_panel_prior"] = pos
    left = panel[keys].assign(_i=panel.index)
    out = pd.merge_asof(
        left.sort_values("game_date"), daily.drop(columns="played").sort_values("game_date"),
        on="game_date", by="player_id", allow_exact_matches=False,
    ).set_index("_i").reindex(panel.index).drop(columns=keys)
    counts = ["miss_streak", "n_panel_prior"]
    out[counts] = out[counts].fillna(0).astype(int)
    return out


def build_features(panel, cfg):
    fc = cfg["features"]
    panel = panel.copy()
    if "played" not in panel:
        panel["played"] = 1.0
    panel = panel.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
    panel["week"] = panel["game_date"] - pd.to_timedelta(panel["game_date"].dt.dayofweek, unit="D")

    pf = panel[panel["played"] == 1.0].sort_values(["player_id", "game_date", "game_id"]).copy()
    pf["top5_min"] = (pf.groupby(["game_id", "team"])["minutes"].rank(ascending=False, method="first") <= 5).astype(float)
    grid = list(cfg["backtest"]["ewma_halflife_grid"])
    hls = sorted(set(fc["ewm_halflives"]) | set(grid))
    state = _post_state(pf, hls, fc["rolling_windows"])
    A = _attach(panel, state, pf)

    same = A["state_season"] == panel["season"]
    has = A["an"].notna()
    f = {}
    for h in fc["ewm_halflives"]:
        f[f"min_ewm{h}"] = A[f"ewm{h}_minutes"]
        for s in STATS:
            f[f"rate_ewm{h}_{s}"] = A[f"ewm{h}_{s}"] / A[f"ewm{h}_minutes"].replace(0, np.nan)
    for w in fc["rolling_windows"]:
        f[f"min_roll{w}"] = A[f"rsum{w}_minutes"] / A[f"rcnt{w}"]
        for s in STATS:
            f[f"rate_roll{w}_{s}"] = A[f"rsum{w}_{s}"] / A[f"rsum{w}_minutes"].replace(0, np.nan)
    for c in TARGETS:
        f[f"raw_roll10_{c}"] = A[f"rsum10_{c}"] / A["rcnt10"]
        f[f"raw_szn_{c}"] = A[f"ssum_{c}"].where(same) / A["sn"].where(same)
        f[f"raw_all_{c}"] = A[f"asum_{c}"] / A["an"]
        for h in grid:
            f[f"raw_ewm{h}_{c}"] = A[f"ewm{h}_{c}"]
    f["min_szn"] = f["raw_szn_minutes"]
    f["min_all"] = f["raw_all_minutes"]
    for s in STATS:
        f[f"rate_szn_{s}"] = A[f"ssum_{s}"].where(same) / A["ssum_minutes"].where(same).replace(0, np.nan)
    f["games_szn"] = A["sn"].where(same, 0).fillna(0)
    f["n_prior"] = A["an"].fillna(0)
    f["min_std10"] = A["min_std10"]
    f["starter_rate10"] = A["starter_rate10"]
    f["days_since_prev"] = (panel["game_date"] - A["state_date"]).dt.days.fillna(LEAGUE_DEFAULT_REST * 4)
    f["is_home"] = panel["is_home"].astype(int)

    mid = fc["ewm_halflives"][1]
    pm = f["proj_min"] = f[f"min_ewm{mid}"]
    for s in STATS:
        f[f"exp_{s}"] = f[f"rate_ewm{mid}_{s}"] * pm

    out = pd.concat([panel, pd.DataFrame(f), _availability_features(panel)], axis=1)

    ctx = team_context(team_game_table(panel), fc["opp_min_games"])
    own = ctx[["game_id", "team", "rest_days", "b2b", "pace_rel"]].rename(
        columns={"rest_days": "team_rest", "b2b": "team_b2b", "pace_rel": "team_pace_rel"})
    opp = ctx.rename(columns={"team": "opp"})
    opp = opp.rename(columns={c: f"opp_{c}" for c in opp.columns if c not in ("game_id", "opp")})
    out = out.merge(own, on=["game_id", "team"], how="left").merge(opp, on=["game_id", "opp"], how="left")
    for c in [c for c in out.columns if c.startswith("opp_allowed_rel_") or c in ("opp_pace_rel", "team_pace_rel")]:
        out[c] = out[c].fillna(1.0)
    return out.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)


def feature_columns(df):
    prefixes = ("rate_", "min_", "exp_", "opp_", "team_", "play_rate")
    extra = {"games_szn", "n_prior", "starter_rate10", "days_since_prev", "is_home", "proj_min",
             "miss_streak", "n_panel_prior"}
    cols = [c for c in df.columns if c.startswith(prefixes) or c in extra]
    return [c for c in cols if c not in STATS and c not in ("opp", "minutes")]
