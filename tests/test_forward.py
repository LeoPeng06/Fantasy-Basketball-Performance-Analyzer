from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from fantasy_quant import forward
from fantasy_quant.data import fetch
from fantasy_quant.data.fetch import schedule_from_games
from fantasy_quant.features import TARGETS
from fantasy_quant.uncertainty import ErrorQuantiles


@pytest.fixture()
def pools():
    rng = np.random.default_rng(0)
    mu = rng.uniform(1, 20, 2000)
    eq = ErrorQuantiles(mu, rng.normal(0, 2, mu.size))
    return {"HGB": {s: eq for s in TARGETS}, "A": {s: eq for s in TARGETS}}


def _run(synth, cfg, pools, tmp_path, raw=None):
    raw = synth if raw is None else raw
    as_of = pd.Timestamp(np.sort(synth["game_date"].unique())[90])
    out = forward.project(cfg, raw, schedule_from_games(synth), as_of, 3, tmp_path, pools, replay=True)
    return as_of, out


def test_projection_ignores_games_on_or_after_as_of(synth, cfg, pools, tmp_path):
    as_of = pd.Timestamp(np.sort(synth["game_date"].unique())[90])
    bad = synth.copy()
    m = bad["game_date"] >= as_of
    bad.loc[m, ["pts", "reb", "ast", "minutes"]] = 999.0
    _, a = _run(synth, cfg, pools, tmp_path / "a")
    _, b = _run(synth, cfg, pools, tmp_path / "b", raw=bad)
    assert len(a) > 10
    cols = [c for c in a.columns if c.startswith(("hgb_", "a_", "q10_", "q90_", "p_"))]
    np.testing.assert_allclose(a[cols].to_numpy(float), b[cols].to_numpy(float), rtol=1e-9)
    assert (a["data_cutoff"] < a["as_of"]).all()


def test_projection_log_is_append_only(synth, cfg, pools, tmp_path):
    _run(synth, cfg, pools, tmp_path)
    with pytest.raises(FileExistsError):
        _run(synth, cfg, pools, tmp_path)


def test_score_joins_actuals_and_counts_misses(synth, cfg, pools, tmp_path):
    as_of, out = _run(synth, cfg, pools, tmp_path)
    assert forward.score(synth, tmp_path)[1]["n_rows"] == 0
    rows, s = forward.score(synth, tmp_path, replay=True)
    assert s["n_rows"] == len(out) and 0 < s["n_played"] <= s["n_rows"]
    played = rows[rows["played"] == 1.0]
    assert (played["pts"].notna()).all()
    # games not yet in the actuals are skipped rather than scored as misses
    early = synth[synth["game_date"] < as_of + pd.Timedelta(days=1)]
    assert forward.score(early, tmp_path, replay=True)[1]["n_rows"] < s["n_rows"]


def test_live_scoring_rejects_late_unverifiable_and_replay_rows(tmp_path):
    base = {"game_id": "0020000001", "as_of": "2026-12-08", "game_date": "2026-12-08",
            "git_hash": "abcdef", "replay": False, "tipoff_utc": "2026-12-09T00:30:00Z"}
    pd.DataFrame([
        dict(base, player_id=1, generated_at_utc="2026-12-09T00:29:00Z", p_play=0.4),
        dict(base, player_id=1, generated_at_utc="2026-12-09T00:31:00Z", p_play=0.9),
        dict(base, player_id=2, generated_at_utc="2026-12-09T00:30:00Z"),
        dict(base, player_id=3, generated_at_utc="bad timestamp"),
        dict(base, player_id=4, generated_at_utc="2026-12-09T00:29:00Z", replay=True),
        dict(base, player_id=5, generated_at_utc="2026-12-09T00:29:00Z", tipoff_utc=None),
    ]).to_csv(tmp_path / "proj_2026-12-08.csv", index=False)
    result = forward.load_projections(tmp_path)
    assert result["player_id"].tolist() == [1]
    assert result["p_play"].tolist() == [0.4]


def test_live_projection_rechecks_tipoff_after_training(synth, cfg, pools, tmp_path, monkeypatch):
    as_of = pd.Timestamp(np.sort(synth["game_date"].unique())[90])
    hist = synth[synth["game_date"] < as_of]
    schedule = schedule_from_games(synth[synth["game_date"] == as_of])
    noon = as_of.tz_localize("UTC") + pd.Timedelta(hours=12)
    schedule["tipoff_utc"] = noon + pd.Timedelta(hours=2)
    early = schedule["game_id"].iloc[0]
    schedule.loc[schedule["game_id"] == early, "tipoff_utc"] = noon + pd.Timedelta(minutes=1)
    clock = iter([noon, noon + pd.Timedelta(minutes=2)])

    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return next(clock).to_pydatetime()

    monkeypatch.setattr(forward, "datetime", Clock)
    result = forward.project(cfg, hist, schedule, as_of, 1, tmp_path, pools)
    assert not result.empty and early not in set(result["game_id"])
    assert len(forward.load_projections(tmp_path)) == len(result)


def test_current_schedule_requires_matching_season_and_uses_eastern_date(cfg):
    assert fetch.live_season(cfg, "2026-12-08") == "2026-27"
    assert fetch.live_season(cfg, "2027-01-01") == "2026-27"
    game = {"gameId": "0022600001", "gameStatus": 1, "gameDateTimeUTC": "2026-12-09T00:30:00Z",
            "homeTeam": {"teamTricode": "NYK"}, "awayTeam": {"teamTricode": "BOS"}}
    schedule = {"leagueSchedule": {"seasonYear": "2026-27", "gameDates": [{"games": [
        game, dict(game, gameId="0022600002", gameStatus=3),
    ]}]}}
    with pytest.raises(ValueError, match="expected 2025-26"):
        fetch._scheduled_team_games(schedule, "2025-26")
    games = fetch._scheduled_team_games(schedule, "2026-27")
    assert len(games) == 2 and games["game_date"].eq(pd.Timestamp("2026-12-08")).all()
    assert games["tipoff_utc"].eq(pd.Timestamp("2026-12-09T00:30:00Z")).all()


@pytest.mark.parametrize("limit", [0, 1])
def test_refresh_preserves_cache_when_feed_is_empty_or_incomplete(synth, cfg, tmp_path, monkeypatch, limit):
    cfg["data"]["raw_dir"] = str(tmp_path)
    old = synth[synth["game_id"].isin(synth["game_id"].unique()[:2])][fetch.COLUMNS]
    path = fetch.live_path(cfg)
    old.to_parquet(path, index=False)

    def offline(season):
        raise TimeoutError

    monkeypatch.setattr(fetch, "fetch_season_nba_api", offline)
    fallback = old[old["game_id"].isin(old["game_id"].unique()[:limit])]
    monkeypatch.setattr(fetch, "fetch_season_cdn", lambda season: fallback)
    with pytest.raises(ValueError, match="live cache unchanged"):
        fetch.refresh_live(cfg)
    pd.testing.assert_frame_equal(pd.read_parquet(path), old.reset_index(drop=True))
