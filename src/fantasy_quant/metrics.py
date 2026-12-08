import numpy as np
import pandas as pd

from . import STATS


def mae(y, p, w=None):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.average(np.abs(y - p), weights=w))


def rmse(y, p, w=None):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.average((y - p) ** 2, weights=w)))


def pct_improvement(model_err, baseline_err):
    """Positive = model has lower error than the baseline."""
    return 100.0 * (baseline_err - model_err) / baseline_err


def pct(makes, attempts):
    return np.divide(makes, attempts, out=np.full(len(attempts), np.nan), where=np.asarray(attempts) > 0)


def weekly_table(rows, model_preds):
    """Aggregate to player-week totals. rows: eval rows with actuals; model_preds: {model: DataFrame[STATS]}."""
    keys = rows[["player_id", "week"]].reset_index(drop=True)
    base = pd.concat([keys, rows[STATS].reset_index(drop=True)], axis=1)
    wk = base.groupby(["player_id", "week"])[STATS].sum()
    out = {"actual": wk}
    for name, p in model_preds.items():
        pk = pd.concat([keys, p[STATS].reset_index(drop=True)], axis=1)
        out[name] = pk.groupby(["player_id", "week"])[STATS].sum()
    return out


def category_metrics(actual, pred, level):
    """One row per category. FG%/FT% are ratios of aggregated makes/attempts, weighted by actual attempts."""
    rec = {}
    for c in ["pts", "reb", "ast", "stl", "blk", "tpm", "tov"]:
        rec[c] = (mae(actual[c], pred[c]), rmse(actual[c], pred[c]))
    for c, m, a in (("fg_pct", "fgm", "fga"), ("ft_pct", "ftm", "fta")):
        ok = actual[a].to_numpy() > 0
        y = pct(actual[m].to_numpy(), actual[a].to_numpy())[ok]
        p = pct(pred[m].to_numpy(), np.maximum(pred[a].to_numpy(), 1e-9))[ok]
        w = actual[a].to_numpy()[ok]
        rec[c] = (mae(y, p, w), rmse(y, p, w))
    return rec
