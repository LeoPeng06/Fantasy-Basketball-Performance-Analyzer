import numpy as np
import pandas as pd

from fantasy_quant import STATS
from fantasy_quant.features import build_features, feature_columns
from fantasy_quant.panel import build_panel

OUTCOMES = STATS + ["minutes", "oreb", "tpa"]


def _corrupt_from(df, cutoff, seed=1):
    """Replace every outcome on/after cutoff with garbage; schedule fields are left intact."""
    rng = np.random.default_rng(seed)
    bad = df.copy()
    m = bad["game_date"] >= cutoff
    for c in OUTCOMES:
        bad.loc[m, c] = rng.integers(0, 200, m.sum()).astype(float) + 1.0
    if "played" in bad:  # availability outcomes are also future information
        bad.loc[m, "played"] = rng.integers(0, 2, m.sum()).astype(float)
    return bad


def _features_before_or_at(df, cfg, cutoff):
    f = build_features(df, cfg)
    f = f[f["game_date"] <= cutoff].set_index(["game_id", "player_id"]).sort_index()
    return f[feature_columns(f)]


def test_features_ignore_outcomes_from_game_date_onward(synth, cfg):
    """A game's features must not change if its own outcome and all later outcomes are altered."""
    panel = build_panel(synth)
    dates = np.sort(synth["game_date"].unique())
    assert (panel["played"] == 0).any(), "panel must contain missed games"
    # cutoffs are real game dates, so rows ON the cutoff day (whose own outcome is corrupted) are checked too
    for cutoff in pd.to_datetime([dates[30], dates[100]]):
        clean = _features_before_or_at(panel, cfg, cutoff)
        corrupt = _features_before_or_at(_corrupt_from(panel, cutoff), cfg, cutoff)
        pd.testing.assert_frame_equal(clean, corrupt, check_exact=False, rtol=1e-9, atol=1e-9)
        assert len(clean) > 100


def test_future_transfer_cannot_erase_prior_missed_games(synth, cfg):
    day = pd.Timestamp(np.sort(synth["game_date"].unique())[35])
    player = synth["player_id"].iloc[0]
    history = synth[synth["game_date"] < day].copy()
    team = history.loc[history["player_id"] == player, "team"].iloc[-1]
    history = history[~((history["player_id"] == player) & (history["game_date"] >= day - pd.Timedelta(days=6)))]
    later = synth[synth["game_date"] == day].copy()
    new_team = later[later["team"] != team].iloc[[0]].assign(player_id=player)
    full = pd.concat([history, later[later["player_id"] != player], new_team], ignore_index=True)
    a, b = [build_features(build_panel(logs), cfg) for logs in (history, full)]
    prior = ["game_id", "team", "played", "forecastable", "play_rate10", "miss_streak"]
    before_a = a.loc[a["player_id"] == player, prior].reset_index(drop=True)
    before_b = b.loc[(b["player_id"] == player) & (b["game_date"] < day), prior].reset_index(drop=True)
    assert before_a["played"].tail(3).eq(0).all()
    pd.testing.assert_frame_equal(before_a, before_b)


def test_leak_detector_has_teeth(synth, cfg):
    """Sanity check: a deliberately leaky feature (unshifted rolling mean) must be caught."""
    cutoff = pd.Timestamp(np.sort(synth["game_date"].unique())[30])

    def leaky(df):
        df = df.sort_values(["player_id", "game_date"]).reset_index(drop=True)
        df["leaky"] = df.groupby("player_id")["pts"].transform(lambda s: s.rolling(5, min_periods=1).mean())
        return df[df["game_date"] <= cutoff].set_index(["game_id", "player_id"]).sort_index()["leaky"]

    a, b = leaky(synth), leaky(_corrupt_from(synth, cutoff))
    assert not np.allclose(a.to_numpy(), b.to_numpy())


def test_first_game_of_a_player_has_no_history_features(synth, cfg):
    f = build_features(build_panel(synth), cfg)
    first = f.sort_values("game_date").groupby("player_id").head(1)
    assert first["n_prior"].eq(0).all()
    assert first["raw_roll10_pts"].isna().all()
    assert first["rate_ewm8_pts"].isna().all()


def test_rest_days_use_only_schedule_dates(synth, cfg):
    f = build_features(build_panel(synth), cfg)
    assert set(f["team_b2b"].unique()) <= {0, 1}
    assert f["team_rest"].between(0, 7).all()


def test_unplayed_future_games_get_features_without_outcomes(synth, cfg):
    """Forward-test rows (played = NaN, stats NaN) must receive the same features as if they were scored later."""
    from fantasy_quant.panel import add_upcoming

    cut = pd.Timestamp(np.sort(synth["game_date"].unique())[60])
    hist, fut = synth[synth["game_date"] < cut], synth[synth["game_date"] == cut]
    sched = fut[["game_id", "game_date", "season", "team", "opp", "is_home"]].drop_duplicates()
    f = build_features(add_upcoming(build_panel(hist), sched), cfg)
    up = f[f["played"].isna()].set_index(["game_id", "player_id"]).sort_index()
    assert len(up) > 10
    full = build_features(build_panel(synth), cfg)
    full = full[full["game_date"] == cut].set_index(["game_id", "player_id"]).sort_index()
    cols = [c for c in feature_columns(up) if not c.startswith("opp_allowed") and c not in ("opp_pace_rel",)]
    common = up.index.intersection(full.index)
    assert len(common) > 10
    pd.testing.assert_frame_equal(up.loc[common, cols], full.loc[common, cols], check_exact=False, rtol=1e-9, atol=1e-9)
