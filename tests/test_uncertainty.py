import numpy as np
import pytest

from fantasy_quant.availability import brier, log_loss
from fantasy_quant.uncertainty import ErrorQuantiles, ResidualStore, coverage, from_json, pinball, to_json


def test_pinball_hand_computed():
    # y=10, quantile preds 8 at q=0.9 -> 0.9*2 ; 12 at q=0.1 -> 0.9*2*... computed below
    assert pinball([10.0], np.array([[8.0]]), qs=[0.9]) == pytest.approx(0.9 * 2)
    assert pinball([10.0], np.array([[12.0]]), qs=[0.9]) == pytest.approx(0.1 * 2)
    assert pinball([10.0], np.array([[12.0]]), qs=[0.1]) == pytest.approx(0.9 * 2)


def test_coverage():
    assert coverage([1, 5, 9], [0, 0, 0], [6, 6, 6]) == pytest.approx(2 / 3)


def test_brier_and_log_loss_hand_computed():
    assert brier([1, 0], [0.8, 0.4]) == pytest.approx((0.04 + 0.16) / 2)
    assert log_loss([1, 0], [0.8, 0.4]) == pytest.approx(-(np.log(0.8) + np.log(0.6)) / 2)


def test_error_quantiles_calibrated_on_fresh_data():
    rng = np.random.default_rng(0)
    mu = rng.uniform(2, 30, 20000)
    y = mu + rng.normal(0, 1, mu.size) * np.sqrt(mu)  # heteroscedastic noise
    eq = ErrorQuantiles(mu[:10000], (y - mu)[:10000])
    q = eq.quantiles(mu[10000:])
    assert coverage(y[10000:], q[:, 0], q[:, 4]) == pytest.approx(0.8, abs=0.02)


def test_sampler_matches_quantiles_and_json_roundtrip():
    rng = np.random.default_rng(1)
    mu = rng.uniform(5, 15, 5000)
    eq = ErrorQuantiles(mu, rng.normal(0, 2, mu.size))
    eq2 = from_json(to_json(eq))
    s = eq2.sample(np.full(2000, 10.0), rng.random((2000, 50)))
    assert abs(s.mean() - 10.0) < 0.2 and abs(s.std() - 2.0) < 0.2


def test_residual_store_only_exposes_added_history():
    st = ResidualStore()
    assert st.snapshot() is None
    st.add(np.full(400, 5.0), np.full(400, 6.0))
    assert st.snapshot() is not None
