"""Per-stat Ridge and gradient-boosting projection models."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import TARGETS


def make_ridge(alpha):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))


def make_hgb(params, seed):
    return HistGradientBoostingRegressor(
        loss="squared_error", random_state=seed, early_stopping=False, **params
    )


def fit_predict(make_model, train, test, feat_cols, stats=TARGETS):
    """Fit one model per stat on `train`, return predictions for `test` (floored at 0)."""
    out = {}
    X_tr, X_te = train[feat_cols].to_numpy(float), test[feat_cols].to_numpy(float)
    for s in stats:
        m = make_model(s)
        m.fit(X_tr, train[s].to_numpy(float))
        out[s] = np.clip(m.predict(X_te), 0, None)
    return pd.DataFrame(out, index=test.index)


def tune_ridge_alpha(train, val, feat_cols, grid):
    best = {}
    X_tr, X_va = train[feat_cols].to_numpy(float), val[feat_cols].to_numpy(float)
    for s in TARGETS:
        scores = []
        for a in grid:
            m = make_ridge(a).fit(X_tr, train[s].to_numpy(float))
            scores.append((np.abs(np.clip(m.predict(X_va), 0, None) - val[s].to_numpy(float)).mean(), a))
        best[s] = min(scores)[1]
    return best
