"""P(player plays) models. Compared against the trailing 10-game play rate."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import AVAIL_FEATURES

P_LO, P_HI = 0.01, 0.99


def make_logit(C=0.3):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=500))


def make_hgb_clf(params, seed):
    p = {k: v for k, v in params.items() if k != "l2_regularization"}
    return HistGradientBoostingClassifier(random_state=seed, early_stopping=False, l2_regularization=params.get("l2_regularization", 0.0), **p)


def fit_proba(model, train, test, cols=AVAIL_FEATURES):
    model.fit(train[cols].to_numpy(float), train["played"].to_numpy(int))
    return pd.Series(np.clip(model.predict_proba(test[cols].to_numpy(float))[:, 1], P_LO, P_HI), index=test.index)


def brier(y, p):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def log_loss(y, p, eps=1e-3):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def classification_metrics(y, p):
    y = np.asarray(y)
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    return {"brier": brier(y, p), "log_loss": log_loss(y, p), "auc": auc, "mean_pred": float(np.mean(p)), "base_rate": float(np.mean(y)), "n": int(len(y))}


def reliability(y, p, edges=(0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0001)):
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.digitize(p, edges[1:-1])
    rows = []
    for k in range(len(edges) - 1):
        m = b == k
        if m.sum():
            rows.append({"bin": f"{edges[k]:.2f}-{min(edges[k + 1], 1):.2f}", "n": int(m.sum()),
                         "mean_pred": float(p[m].mean()), "observed": float(y[m].mean())})
    return pd.DataFrame(rows)
