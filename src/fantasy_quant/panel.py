"""Infer roster membership from prior appearances, not future team changes."""
import numpy as np
import pandas as pd

from . import STATS

OUTCOME_COLS = STATS + ["minutes", "oreb", "tpa"]
KEY = ["game_id", "game_date", "season", "team", "opp", "is_home"]
RECENT_TEAM_GAMES = 20


def build_panel(played):
    team_games = played[KEY].drop_duplicates()
    dates = team_games[["team", "game_date"]].drop_duplicates().sort_values("game_date")
    dates["recent_from"] = dates.groupby("team")["game_date"].shift(RECENT_TEAM_GAMES).fillna(pd.Timestamp.min)
    team_games = team_games.merge(dates, on=["team", "game_date"])
    keys = ["game_id", "player_id", "team"]

    pairs = played[["player_id", "team"]].drop_duplicates()
    candidates = team_games.merge(pairs, on="team").sort_values("game_date")
    prior = played[["player_id", "team", "game_date", "game_id", "player_name"]].sort_values(
        ["game_date", "game_id"]
    ).drop(columns="game_id").rename(columns={"team": "prior_team", "game_date": "prior_date"})
    slots = pd.merge_asof(
        candidates, prior, left_on="game_date", right_on="prior_date", by="player_id",
        allow_exact_matches=False,
    )
    slots = slots.loc[
        (slots["team"] == slots["prior_team"]) & (slots["prior_date"] >= slots["recent_from"]),
        KEY + ["player_id", "player_name"],
    ].assign(forecastable=True)
    actual = played[KEY + ["player_id", "player_name"] + OUTCOME_COLS].assign(played=1.0)
    labels = actual[keys + OUTCOME_COLS + ["played"]]
    slots = slots.merge(labels, on=keys, how="left", validate="one_to_one")
    slots["played"] = slots["played"].fillna(0.0)
    # Keep debuts and unanticipated transfers for Box Score and player history, not evaluation.
    unmatched = actual.merge(slots[keys].assign(forecastable=True), on=keys, how="left")
    unmatched = unmatched[unmatched["forecastable"].isna()].assign(forecastable=False)
    return pd.concat([slots, unmatched], ignore_index=True).sort_values(
        ["game_date", "game_id", "player_id", "team"]
    ).reset_index(drop=True)


def recent_roster(played, team_games, recent_team_games=RECENT_TEAM_GAMES):
    last = played.sort_values(["game_date", "game_id"]).groupby("player_id").tail(1)
    dates = team_games[["team", "game_date"]].drop_duplicates().sort_values("game_date")
    cutoff = dates.groupby("team").tail(recent_team_games).groupby("team")["game_date"].min().rename("recent_from")
    candidates = last.join(cutoff, on="team")
    return candidates[candidates["game_date"] >= candidates["recent_from"]].drop(columns="recent_from")


def add_upcoming(panel, upcoming, recent_team_games=RECENT_TEAM_GAMES):
    """Append unplayed rows (played=NaN) for scheduled games.

    upcoming: DataFrame with KEY columns for future team-games. A player is projected for team T
    if his latest appearance was for T within its last `recent_team_games` games.
    """
    cand = recent_roster(panel[panel["played"] == 1.0], panel, recent_team_games)
    cand = cand[["player_id", "team", "player_name"]]
    new = cand.merge(upcoming[KEY], on="team")
    for c in OUTCOME_COLS:
        new[c] = np.nan
    new["played"] = np.nan
    new["forecastable"] = True
    return pd.concat([panel, new[panel.columns]], ignore_index=True).sort_values(
        ["game_date", "game_id", "player_id"]).reset_index(drop=True)
