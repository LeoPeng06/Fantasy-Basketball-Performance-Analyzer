import numpy as np
import pandas as pd
import pytest

from fantasy_quant.config import load_config

TEAMS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


def make_synthetic_logs(seed=0, n_days=70, players_per_team=9):
    """Small synthetic league with the same schema as the cached parquet. Used ONLY by tests."""
    rng = np.random.default_rng(seed)
    base = {t: rng.uniform(0.5, 1.5, 6) for t in TEAMS}
    rows, gid = [], 0
    for season, start in (("2021-22", "2021-10-19"), ("2022-23", "2022-10-18")):
        for d in range(n_days):
            date = pd.Timestamp(start) + pd.Timedelta(days=2 * d)
            order = rng.permutation(TEAMS)
            for i in range(0, len(order), 2):
                home, away = order[i], order[i + 1]
                gid += 1
                for team, opp, is_home in ((home, away, True), (away, home, False)):
                    for k in range(players_per_team):
                        if rng.random() < 0.08:
                            continue  # DNP
                        pid = TEAMS.index(team) * 100 + k
                        minutes = max(4.0, rng.normal(34 - 3 * k, 3))
                        lam = base[team] * (0.35 - 0.02 * k) * minutes / 6
                        fga = rng.poisson(0.45 * minutes * (1 - 0.04 * k))
                        fta = rng.poisson(0.12 * minutes)
                        rows.append({
                            "game_id": f"002{gid:07d}", "game_date": date, "season": season,
                            "team": team, "opp": opp, "is_home": is_home, "player_id": pid,
                            "player_name": f"P{pid}", "minutes": minutes,
                            "pts": rng.poisson(lam[0] * 5), "reb": rng.poisson(lam[1] * 2),
                            "oreb": rng.poisson(0.5), "ast": rng.poisson(lam[2] * 1.5),
                            "stl": rng.poisson(lam[3] * 0.4), "blk": rng.poisson(lam[4] * 0.3),
                            "tov": rng.poisson(lam[5] * 0.8), "fgm": int(fga * 0.46), "fga": fga,
                            "tpm": rng.poisson(1.0), "tpa": rng.poisson(2.5),
                            "ftm": int(fta * 0.78), "fta": fta,
                        })
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def synth():
    return make_synthetic_logs()


@pytest.fixture()
def cfg():
    c = load_config()
    c["features"]["min_avg_minutes"] = 10
    c["features"]["opp_min_games"] = 3
    c["backtest"]["warmup_season"] = "2021-22"
    c["backtest"]["tune_split_date"] = "2022-01-10"
    c["backtest"]["retrain_every_weeks"] = 4
    c["backtest"]["hgb"] = {"max_iter": 20, "learning_rate": 0.1, "max_depth": 3, "min_samples_leaf": 20}
    c["matchups"].update({"n_teams": 4, "roster_size": 3, "pairings_per_week": 3})
    return c
