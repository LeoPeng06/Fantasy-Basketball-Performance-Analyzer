"""Baseline projections (all read prior-only values from the feature frame)."""
import numpy as np
import pandas as pd

from .features import TARGETS


def last10(df):
    """Baseline A: mean of the player's previous 10 PLAYED games (the legacy method)."""
    return pd.DataFrame({c: df[f"raw_roll10_{c}"] for c in TARGETS})


def season_to_date(df):
    """Baseline B: in-season mean of prior games; first game of a season falls back to career-to-date."""
    return pd.DataFrame({c: df[f"raw_szn_{c}"].fillna(df[f"raw_all_{c}"]) for c in TARGETS})


def ewma(df, halflife_by_stat):
    """EWMA of raw per-game stats, one half-life (in played games) per stat."""
    return pd.DataFrame({c: df[f"raw_ewm{halflife_by_stat[c]}_{c}"] for c in TARGETS})


def tune_ewma_halflife(df, val_mask, grid):
    """Pick, per target, the half-life minimizing validation MAE (validation = tuning season only)."""
    val = df[val_mask]
    best = {}
    for c in TARGETS:
        errs = {h: (val[f"raw_ewm{h}_{c}"] - val[c]).abs().mean() for h in grid}
        best[c] = min(errs, key=errs.get)
    return best
