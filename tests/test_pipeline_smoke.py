import numpy as np
import pandas as pd

from fantasy_quant import STATS
from fantasy_quant.backtest import POINT_SYSTEMS, interval_table, run_backtest
from fantasy_quant.features import TARGETS, build_features
from fantasy_quant.matchups import draft_before_week, snake_assign, summarize
from fantasy_quant.panel import build_panel


def _result(synth, cfg):
    return run_backtest(build_features(build_panel(synth), cfg), cfg)


def test_walk_forward_end_to_end(synth, cfg):
    res = _result(synth, cfg)
    assert len(res.test) > 500
    assert (res.test["season"] > cfg["backtest"]["warmup_season"]).all()
    for name in ("A", "B", "EWMA", "Ridge", "HGB"):
        assert res.mu[name].shape == (len(res.test), len(TARGETS))
        assert (res.mu[name] >= 0).all().all()
    for name in ("playrate", "logit", "hgb"):
        assert res.p[name].between(0, 1).all()
    s_point, s_prob = summarize(res.sim, list(POINT_SYSTEMS), ["A_last10", "A+playrate", "HGB+avail"], "A_last10", n_boot=50)
    assert s_point["winner_accuracy"].between(0, 1).all()
    assert s_prob["brier"].between(0, 1).all()


def test_intervals_are_ordered_and_roughly_calibrated(synth, cfg):
    res = _result(synth, cfg)
    t = interval_table(res.intervals)
    assert len(t) and (t["width80"] >= t["width50"]).all()
    assert t["cov80"].between(0.6, 0.95).all()


def test_models_never_train_on_test_block(synth, cfg, monkeypatch):
    from fantasy_quant import models

    seen = []
    orig = models.fit_predict

    def spy(make, train, test, cols, stats=TARGETS):
        seen.append((train["game_date"].max(), test["game_date"].min()))
        return orig(make, train, test, cols, stats)

    monkeypatch.setattr(models, "fit_predict", spy)
    _result(synth, cfg)
    assert seen and all(tr < te for tr, te in seen)


def test_snake_draft_order():
    t = snake_assign(list(range(8)), 4, 2)
    assert t[0] == [0, 7] and t[3] == [3, 4]


def test_matchup_draft_is_locked_before_week(synth, cfg):
    week = pd.Timestamp("2022-01-10")
    history = build_panel(synth[synth["game_date"] < week])
    full = build_panel(synth)
    original = draft_before_week(history, week, cfg)
    assert len(original) == cfg["matchups"]["n_teams"] * cfg["matchups"]["roster_size"]
    assert draft_before_week(full, week, cfg) == original


def test_makes_never_exceed_attempts():
    from fantasy_quant.backtest import enforce_makes_le_attempts

    p = pd.DataFrame({"fgm": [3.0, 1.0], "fga": [2.0, 5.0], "ftm": [0.0, 4.0], "fta": [0.0, 2.0]})
    q = enforce_makes_le_attempts(p)
    assert q["fgm"].tolist() == [2.0, 1.0] and q["ftm"].tolist() == [0.0, 2.0]
