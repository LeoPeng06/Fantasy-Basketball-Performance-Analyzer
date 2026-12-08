import json
import logging

import numpy as np
import pandas as pd

from . import CATEGORIES, STATS
from .availability import classification_metrics, reliability
from .backtest import POINT_SYSTEMS, PROB_SYSTEMS, interval_table, run_backtest
from .config import resolve
from .data.fetch import load_player_games
from .features import TARGETS, build_features
from .matchups import prob_reliability, summarize
from .metrics import category_metrics, mae, pct_improvement, rmse, weekly_table
from .panel import build_panel
from .report import write_report
from .uncertainty import to_json

log = logging.getLogger(__name__)
BASELINE = "A_last10"
GAME_MODELS = {"A_last10": "A", "B_season_to_date": "B", "EWMA": "EWMA", "Ridge": "Ridge", "HGB": "HGB"}


def metric_frame(actual, preds, level):
    recs = []
    base = category_metrics(actual, preds[BASELINE], level)
    for m, p in preds.items():
        cm = category_metrics(actual, p, level)
        for c in CATEGORIES:
            recs.append({
                "level": level, "model": m, "category": c, "mae": cm[c][0], "rmse": cm[c][1],
                "mae_vs_A_pct": pct_improvement(cm[c][0], base[c][0]),
                "rmse_vs_A_pct": pct_improvement(cm[c][1], base[c][1]),
            })
    return pd.DataFrame(recs)


def expected_stats(res):
    """Availability-aware expectation p * mu per system (p is None -> assumed to play)."""
    out = {}
    for name, (mk, pk) in POINT_SYSTEMS.items():
        mu = res.mu[mk][STATS]
        out[name] = mu if pk is None else mu.mul(res.p[pk], axis=0)
    return out


def run_pipeline(cfg):
    out_dir = resolve(cfg, cfg["output"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_player_games(cfg)
    log.info("loaded %d player-games, %d games", len(raw), raw["game_id"].nunique())
    df = build_features(build_panel(raw), cfg)
    res = run_backtest(df, cfg)
    test = res.test
    played = test["played"] == 1.0
    log.info("scored %d panel rows (%d played)", len(test), int(played.sum()))

    # Game level, conditional on playing (the Phase-1 comparison, plus minutes)
    tp = test[played]
    game_preds = {name: res.mu[k].loc[tp.index] for name, k in GAME_MODELS.items()}
    game_metrics = metric_frame(tp[STATS], {m: p[STATS] for m, p in game_preds.items()}, "game")
    minutes = pd.DataFrame([
        {"model": m, "mae": mae(tp["minutes"], p["minutes"]), "rmse": rmse(tp["minutes"], p["minutes"])}
        for m, p in game_preds.items()])
    minutes["mae_vs_A_pct"] = pct_improvement(minutes["mae"], minutes.set_index("model").loc[BASELINE, "mae"])

    # Weekly, with availability: every scheduled game counts, a missed game is a zero
    actual_rows = test.copy()
    actual_rows[STATS] = actual_rows[STATS].fillna(0.0)
    exp = expected_stats(res)
    wk = weekly_table(actual_rows, exp)
    week_metrics = metric_frame(wk["actual"], {m: wk[m] for m in exp}, "week_avail")

    # Availability model quality
    y = test["played"].to_numpy()
    avail_preds = {"play_rate10": res.p["playrate"], "Logistic": res.p["logit"], "HGB": res.p["hgb"]}
    avail = pd.DataFrame([{"model": m, **classification_metrics(y, p.loc[test.index])} for m, p in avail_preds.items()])
    avail_rel = reliability(y, res.p["hgb"].loc[test.index])

    # Uncertainty
    intervals = interval_table(res.intervals)

    # Matchups
    point, prob = summarize(res.sim, list(POINT_SYSTEMS), list(PROB_SYSTEMS), BASELINE)
    rel = prob_reliability(res.sim, "HGB+avail")

    metrics = pd.concat([game_metrics, week_metrics], ignore_index=True)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    minutes.to_csv(out_dir / "minutes.csv", index=False)
    avail.to_csv(out_dir / "availability.csv", index=False)
    avail_rel.to_csv(out_dir / "availability_reliability.csv", index=False)
    intervals.to_csv(out_dir / "intervals.csv", index=False)
    point.to_csv(out_dir / "matchups.csv", index=False)
    prob.to_csv(out_dir / "matchup_probabilities.csv", index=False)
    rel.to_csv(out_dir / "matchup_reliability.csv", index=False)
    (out_dir / "pools.json").write_text(json.dumps(
        {pk: {s: to_json(eq) for s, eq in d.items()} for pk, d in res.final_pools.items()}))
    pred_out = test[["game_id", "game_date", "player_id", "player_name", "week", "played"] + TARGETS].copy()
    for m, k in GAME_MODELS.items():
        for s in TARGETS:
            pred_out[f"{m}_{s}"] = res.mu[k][s].to_numpy()
    for k, v in res.p.items():
        pred_out[f"p_{k}"] = v.loc[test.index].to_numpy()
    pred_out.to_parquet(out_dir / "predictions.parquet", index=False)  # gitignored
    (out_dir / "tuning.json").write_text(json.dumps(res.info, indent=2, default=str))

    summary = {
        "player_games_total": int(len(raw)),
        "games_total": int(raw["game_id"].nunique()),
        "seasons": sorted(raw["season"].unique().tolist()),
        "scored_rows": int(len(test)),
        "scored_player_games": int(played.sum()),
        "dnp_rate": float(1 - played.mean()),
        "scored_players": int(test["player_id"].nunique()),
        "tune_season": cfg["backtest"]["warmup_season"],
        "scored_seasons": sorted(test["season"].unique().tolist()),
        "scored_player_weeks": int(len(wk["actual"])),
        "test_start": str(test["game_date"].min().date()),
        "test_end": str(test["game_date"].max().date()),
        **res.info,
    }
    meta = resolve(cfg, cfg["data"]["raw_dir"]) / "meta.json"
    summary["data_sources"] = json.loads(meta.read_text()) if meta.exists() else {}
    tables = {"metrics": metrics, "minutes": minutes, "avail": avail, "avail_rel": avail_rel,
              "intervals": intervals, "point": point, "prob": prob, "matchup_rel": rel}
    write_report(cfg, out_dir, summary, tables)
    return res
