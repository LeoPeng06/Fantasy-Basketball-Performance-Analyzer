"""Walk-forward backtest: refit on everything strictly before each block, predict the block, roll on.

Blocks start at `tune_split_date`; blocks inside the warmup season are used only to build the
out-of-sample error pools that calibrate prediction intervals, and are never scored. Hyperparameters
(EWMA half-life, ridge alpha) are tuned on the warmup season only.
"""
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import baselines, models
from .availability import fit_proba, make_hgb_clf, make_logit
from .features import AVAIL_FEATURES, TARGETS, feature_columns
from .matchups import simulate_block
from .uncertainty import ResidualStore, coverage, pinball

log = logging.getLogger(__name__)

# system -> (mean model, availability model | None); None means "assumed to play"
POINT_SYSTEMS = {
    "A_last10": ("A", None), "B_season_to_date": ("B", None), "EWMA": ("EWMA", None),
    "Ridge": ("Ridge", None), "HGB": ("HGB", None),
    "A+playrate": ("A", "playrate"), "Ridge+avail": ("Ridge", "logit"), "HGB+avail": ("HGB", "hgb"),
}
PROB_SYSTEMS = {"A_last10": ("A", None, "A"), "A+playrate": ("A", "playrate", "A"), "HGB+avail": ("HGB", "hgb", "HGB")}
INTERVAL_MODELS = {"A_last10": ("A", "A"), "HGB": ("HGB", "HGB")}


def eligible_mask(df, cfg):
    fc = cfg["features"]
    return (df["n_prior"] >= fc["min_history_games"]) & (df["min_roll10"] >= fc["min_avg_minutes"])


def tune(df, elig, cfg, feat_cols):
    """Hyperparameters are chosen on the warmup season only; test seasons are never touched."""
    bc = cfg["backtest"]
    warm = (df["season"] == bc["warmup_season"]) & (df["played"] == 1.0)
    split = pd.Timestamp(bc["tune_split_date"])
    fit = df[warm & elig & (df["game_date"] < split)]
    val_mask = warm & elig & (df["game_date"] >= split)
    hl = baselines.tune_ewma_halflife(df, val_mask, bc["ewma_halflife_grid"])
    alpha = models.tune_ridge_alpha(fit, df[val_mask], feat_cols, bc["ridge_alpha_grid"])
    return hl, alpha


def enforce_makes_le_attempts(p):
    """Makes and attempts are projected independently; make them coherent (applied to every model)."""
    p = p.copy()
    p["fgm"] = np.minimum(p["fgm"], p["fga"])
    p["ftm"] = np.minimum(p["ftm"], p["fta"])
    return p


def fit_models(train_played, test, feat_cols, alpha, cfg):
    bc = cfg["backtest"]
    return {
        "Ridge": enforce_makes_le_attempts(models.fit_predict(lambda s: models.make_ridge(alpha[s]), train_played, test, feat_cols)),
        "HGB": enforce_makes_le_attempts(models.fit_predict(lambda s: models.make_hgb(bc["hgb"], bc["seed"]), train_played, test, feat_cols)),
    }


def fit_availability(train_known, test, cfg):
    bc = cfg["backtest"]
    return {
        "logit": fit_proba(make_logit(bc["logit_C"]), train_known, test),
        "hgb": fit_proba(make_hgb_clf(bc["hgb_clf"], bc["seed"]), train_known, test),
    }


@dataclass
class BacktestResult:
    test: pd.DataFrame
    mu: dict
    p: dict
    info: dict
    intervals: dict = field(default_factory=dict)  # (model, stat) -> (y, quantile matrix)
    sim: pd.DataFrame = None
    final_pools: dict = field(default_factory=dict)


def run_backtest(df, cfg):
    bc = cfg["backtest"]
    feat_cols = feature_columns(df)
    elig = eligible_mask(df, cfg) & df["forecastable"]
    known = df["played"].notna()
    hl, alpha = tune(df, elig, cfg, feat_cols)
    log.info("tuned EWMA half-lives: %s", hl)

    ew = baselines.ewma(df, hl)
    A_all, B_all = baselines.last10(df), baselines.season_to_date(df)
    split = pd.Timestamp(bc["tune_split_date"])
    scored = elig & known & (df["season"] > bc["warmup_season"])  # "YYYY-YY" sorts chronologically
    blockable = df[elig & known & (df["game_date"] >= split)]
    k = bc["retrain_every_weeks"]
    # blocks never straddle a season boundary, so early-season games get a fresh refit
    blocks = []
    for _, sg in blockable.groupby("season"):
        wk = sorted(sg["week"].unique())
        blocks += [wk[j : j + k] for j in range(0, len(wk), k)]
    rng = np.random.default_rng(bc["seed"])
    stores = {(pk, s): ResidualStore() for pk in ("A", "HGB") for s in TARGETS}

    mu_parts = {n: [] for n in ("A", "B", "EWMA", "Ridge", "HGB")}
    p_parts = {n: [] for n in ("playrate", "logit", "hgb")}
    test_parts, sim_parts = [], []
    iv = {(m, s): ([], []) for m in INTERVAL_MODELS for s in TARGETS}

    for i, block in enumerate(blocks):
        start = block[0]
        blk = blockable[blockable["week"].isin(block)]
        tr_all = df[elig & known & (df["game_date"] < start)]
        tr_play = tr_all[tr_all["played"] == 1.0]
        assert tr_all["game_date"].max() < blk["game_date"].min(), "train/test overlap"

        m = {
            "A": enforce_makes_le_attempts(A_all.loc[blk.index]),
            "B": enforce_makes_le_attempts(B_all.loc[blk.index]),
            "EWMA": enforce_makes_le_attempts(ew.loc[blk.index]),
            **fit_models(tr_play, blk, feat_cols, alpha, cfg),
        }
        av = fit_availability(tr_all, blk, cfg)
        pr = {"playrate": blk["play_rate10"].fillna(tr_all["played"].mean()).clip(0.01, 0.99), **av}

        pools = {}
        for pk in ("A", "HGB"):
            snaps = {s: stores[(pk, s)].snapshot() for s in TARGETS}
            pools[pk] = None if any(v is None for v in snaps.values()) else snaps

        is_scored = scored.loc[blk.index].to_numpy()
        if is_scored.any():
            sb = blk[is_scored]
            for name in mu_parts:
                mu_parts[name].append(m[name].loc[sb.index])
            for name in p_parts:
                p_parts[name].append(pr[name].loc[sb.index])
            test_parts.append(sb)
            played_sb = sb[sb["played"] == 1.0]
            for mname, (mk, pk) in INTERVAL_MODELS.items():
                if pools[pk] is None:
                    continue
                for s in TARGETS:
                    q = pools[pk][s].quantiles(m[mk].loc[played_sb.index, s].to_numpy())
                    iv[(mname, s)][0].append(played_sb[s].to_numpy(float))
                    iv[(mname, s)][1].append(np.maximum(q, 0))
            sim_parts.append(simulate_block(sb, df, m, pr, POINT_SYSTEMS, PROB_SYSTEMS, pools, cfg, rng))

        played_b = blk[blk["played"] == 1.0]
        for pk, mk in (("A", "A"), ("HGB", "HGB")):
            for s in TARGETS:
                stores[(pk, s)].add(m[mk].loc[played_b.index, s].to_numpy(), played_b[s].to_numpy(float))
        log.info("block %d/%d (%s): train=%d block=%d scored=%d", i + 1, len(blocks), start.date(),
                 len(tr_all), len(blk), int(is_scored.sum()))

    test = pd.concat(test_parts)
    mu = {n: pd.concat(v) for n, v in mu_parts.items()}
    p = {n: pd.concat(v) for n, v in p_parts.items()}
    for n, d in mu.items():
        assert not d.isna().any().any(), f"NaN projections in {n}"
    intervals = {key: (np.concatenate(y), np.concatenate(q)) for key, (y, q) in iv.items() if y}
    final_pools = {pk: {s: stores[(pk, s)].snapshot() for s in TARGETS} for pk in ("A", "HGB")}
    info = {"ewma_halflife": hl, "ridge_alpha": alpha, "n_features": len(feat_cols), "n_avail_features": len(AVAIL_FEATURES)}
    return BacktestResult(test, mu, p, info, intervals, pd.concat(sim_parts, ignore_index=True), final_pools)


def interval_table(intervals):
    """80% and 50% central interval coverage, mean widths and mean pinball loss (conditional on playing)."""
    rows = []
    for (model, stat), (y, q) in intervals.items():
        rows.append({
            "model": model, "target": stat, "n": len(y),
            "cov80": coverage(y, q[:, 0], q[:, 4]), "cov50": coverage(y, q[:, 1], q[:, 3]),
            "width80": float(np.mean(q[:, 4] - q[:, 0])), "width50": float(np.mean(q[:, 3] - q[:, 1])),
            "pinball": pinball(y, q),
        })
    return pd.DataFrame(rows)
