import numpy as np
import pandas as pd
import pytest

from fantasy_quant.metrics import category_metrics, mae, pct_improvement, rmse


def test_mae_rmse_hand_computed():
    y, p = [3, 5, 10], [2, 7, 10]
    assert mae(y, p) == pytest.approx(1.0)  # (1+2+0)/3
    assert rmse(y, p) == pytest.approx(np.sqrt(5 / 3))  # (1+4+0)/3


def test_weighted_mae():
    assert mae([0, 10], [0, 0], w=[3, 1]) == pytest.approx(2.5)


def test_pct_improvement_sign_and_value():
    assert pct_improvement(8.0, 10.0) == pytest.approx(20.0)  # lower error = positive
    assert pct_improvement(12.0, 10.0) == pytest.approx(-20.0)


def test_fg_pct_uses_aggregated_makes_and_attempts():
    cols = ["pts", "reb", "ast", "stl", "blk", "tpm", "tov", "fgm", "fga", "ftm", "fta"]
    actual = pd.DataFrame([dict.fromkeys(cols, 1.0)] * 2)
    actual["fgm"], actual["fga"] = [5.0, 0.0], [10.0, 0.0]  # second row has no attempts: ignored
    pred = actual.copy()
    pred["fgm"], pred["fga"] = [6.0, 3.0], [10.0, 3.0]
    m = category_metrics(actual, pred, "game")
    assert m["fg_pct"][0] == pytest.approx(0.1)  # |0.5-0.6|, zero-attempt row excluded
    assert m["pts"][0] == 0.0
