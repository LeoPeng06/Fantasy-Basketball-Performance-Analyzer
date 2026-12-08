"""Calibrated predictive distributions from out-of-sample errors (walk-forward conformal style).

For each (model, stat) the residuals y - mu of EARLIER walk-forward blocks are pooled and
split into bins of the predicted mean; a prediction's distribution is mu + the empirical
residual quantiles of its bin. Only past out-of-sample errors are used, so intervals are
leakage-free and calibrated by construction when error behaviour is stationary.
"""
import numpy as np

QS = [0.1, 0.25, 0.5, 0.75, 0.9]
GRID = np.linspace(0, 1, 101)
MIN_POOL = 300


class ErrorQuantiles:
    def __init__(self, mu, res, n_bins=6):
        mu, res = np.asarray(mu, float), np.asarray(res, float)
        self.edges = np.unique(np.quantile(mu, np.linspace(0, 1, n_bins + 1)[1:-1]))
        b = np.searchsorted(self.edges, mu)
        overall = np.quantile(res, GRID)
        self.table = np.stack([
            np.quantile(res[b == k], GRID) if (b == k).sum() >= 30 else overall
            for k in range(len(self.edges) + 1)
        ])

    def _bin(self, mu):
        return np.searchsorted(self.edges, np.asarray(mu, float))

    def quantiles(self, mu, qs=QS):
        b = self._bin(mu)
        return np.asarray(mu, float)[:, None] + np.stack([self.table[b, int(round(q * 100))] for q in qs], axis=1)

    def sample(self, mu, u):
        """mu: (n,), u: (n, D) uniform draws -> (n, D) samples from the predictive distribution."""
        b = self._bin(mu)[:, None]
        pos = u * 100.0
        lo = np.clip(np.floor(pos).astype(int), 0, 99)
        frac = pos - lo
        return np.asarray(mu, float)[:, None] + self.table[b, lo] * (1 - frac) + self.table[b, lo + 1] * frac


class ResidualStore:
    def __init__(self):
        self.mu, self.res = [], []
        self.n = 0

    def add(self, mu, y):
        self.mu.append(np.asarray(mu, float))
        self.res.append(np.asarray(y, float) - np.asarray(mu, float))
        self.n += len(mu)

    def snapshot(self):
        if self.n < MIN_POOL:
            return None
        return ErrorQuantiles(np.concatenate(self.mu), np.concatenate(self.res))


def pinball(y, qpred, qs=QS):
    y = np.asarray(y, float)[:, None]
    d = y - qpred
    q = np.asarray(qs)[None, :]
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def coverage(y, lo, hi):
    y = np.asarray(y, float)
    return float(np.mean((y >= lo) & (y <= hi)))


def to_json(eq):
    return {"edges": eq.edges.tolist(), "table": eq.table.tolist()}


def from_json(d):
    eq = ErrorQuantiles.__new__(ErrorQuantiles)
    eq.edges, eq.table = np.asarray(d["edges"], float), np.asarray(d["table"], float)
    return eq
