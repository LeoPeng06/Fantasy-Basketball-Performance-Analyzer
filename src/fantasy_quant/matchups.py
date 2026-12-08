"""Simulated weekly 12-team 9-category head-to-head matchups.

Rosters are snake-drafted before the week from career-to-date stats. Forecasts are
updated before each game, not locked when the roster is drafted.

Two kinds of predictions are scored per pairing:
  * point: the team with the higher projected category total wins more categories (accuracy);
  * probabilistic: Monte Carlo over the calibrated predictive distributions gives P(team A wins),
    scored with Brier score and log loss. Stats are sampled independently (a stated limitation).
"""
import numpy as np
import pandas as pd

from .features import TARGETS
from .panel import recent_roster

COUNT_CATS = ["pts", "reb", "ast", "stl", "blk", "tpm"]
STATS = TARGETS[:-1]
IDX = {s: i for i, s in enumerate(STATS)}


def team_cats(tot):
    """tot: dict stat -> array (...,). Returns array (..., 9): 6 counting, fg%, ft%, tov (sign-flipped so higher wins)."""
    fg = np.nan_to_num(tot["fgm"] / np.where(tot["fga"] > 0, tot["fga"], np.nan), nan=0.0)
    ft = np.nan_to_num(tot["ftm"] / np.where(tot["fta"] > 0, tot["fta"], np.nan), nan=0.0)
    cols = [tot[c] for c in COUNT_CATS] + [fg, ft, -tot["tov"]]
    return np.stack(cols, axis=-1)


def cat_points(a, b):
    return (a > b).sum(-1) + 0.5 * (a == b).sum(-1)


def draft_value(first_rows):
    z = pd.DataFrame(index=first_rows.index)
    lg_fg = first_rows["raw_all_fgm"].sum() / max(first_rows["raw_all_fga"].sum(), 1e-9)
    lg_ft = first_rows["raw_all_ftm"].sum() / max(first_rows["raw_all_fta"].sum(), 1e-9)
    comps = {c: first_rows[f"raw_all_{c}"] for c in COUNT_CATS}
    comps["tov"] = -first_rows["raw_all_tov"]
    comps["fg"] = first_rows["raw_all_fgm"] - lg_fg * first_rows["raw_all_fga"]
    comps["ft"] = first_rows["raw_all_ftm"] - lg_ft * first_rows["raw_all_fta"]
    for k, v in comps.items():
        z[k] = (v - v.mean()) / (v.std() or 1.0)
    return z.sum(axis=1)


def snake_assign(player_ids, n_teams, roster_size):
    teams = {t: [] for t in range(n_teams)}
    for i, p in enumerate(player_ids[: n_teams * roster_size]):
        rnd, pos = divmod(i, n_teams)
        t = pos if rnd % 2 == 0 else n_teams - 1 - pos
        teams[t].append(p)
    return teams


def _team_totals(values, team_idx, n_teams):
    """values: (n, ...) -> (n_teams, ...) sums by team."""
    out = np.zeros((n_teams,) + values.shape[1:])
    np.add.at(out, team_idx, values)
    return out


def _sample_system(mu, p, pool, U, B):
    """mu: (n, 11), p: (n,), pool: {stat: ErrorQuantiles}. Returns dict stat -> (n, D) samples."""
    out = {}
    for s in STATS:
        out[s] = np.clip(pool[s].sample(mu[:, IDX[s]], U[:, :, IDX[s]]), 0, None)
    out["fgm"] = np.minimum(out["fgm"], out["fga"])
    out["ftm"] = np.minimum(out["ftm"], out["fta"])
    play = (B < p[:, None]).astype(float)
    return {s: v * play for s, v in out.items()}


def draft_before_week(panel, week, cfg):
    history = panel[panel["game_date"] < week]
    played = history[history["played"] == 1]
    recent = recent_roster(played, history)
    by_player = played.groupby("player_id")
    thresholds = cfg["features"]
    minutes = played.sort_values(["game_date", "game_id"]).groupby("player_id").tail(10)
    eligible = (by_player.size() >= thresholds["min_history_games"]) & (
        minutes.groupby("player_id")["minutes"].mean() >= thresholds["min_avg_minutes"]
    )
    ids = eligible[eligible].index.intersection(recent["player_id"])
    mc = cfg["matchups"]
    if len(ids) < mc["n_teams"] * mc["roster_size"]:
        return {}
    value = draft_value(by_player[STATS].mean().loc[ids].add_prefix("raw_all_"))
    ranked = value.sort_values(ascending=False, kind="stable")
    return {player: team for team, players in snake_assign(
        ranked.index, mc["n_teams"], mc["roster_size"]
    ).items() for player in players}


def simulate_block(rows, panel, mu, p, point_systems, prob_systems, pools, cfg, rng):
    """rows: scored panel rows of one walk-forward block (played or not).

    mu: {name: DataFrame[TARGETS]}; p: {name: Series}; point_systems: {system: (mu, p|None)};
    prob_systems: {system: (mu, p|None, pool)}; pools: {pool: {stat: ErrorQuantiles}} or None.
    """
    mc = cfg["matchups"]
    n_teams, D = mc["n_teams"], mc["mc_draws"]
    records = []
    for week, wk in rows.groupby("week"):
        pid_to_team = draft_before_week(panel, week, cfg)
        if not pid_to_team:
            continue
        w = wk[wk["player_id"].isin(pid_to_team)]
        tidx = w["player_id"].map(pid_to_team).to_numpy()
        played = panel[(panel["week"] == week) & (panel["played"] == 1) & panel["player_id"].isin(pid_to_team)]
        actual_idx = played["player_id"].map(pid_to_team).to_numpy()
        actual = {s: _team_totals(played[s].to_numpy(float), actual_idx, n_teams) for s in STATS}
        act = team_cats(actual)

        def expected(name):
            m, pn = point_systems[name]
            vals = mu[m].loc[w.index, STATS].to_numpy(float)
            if pn is not None:
                vals = vals * p[pn].loc[w.index].to_numpy(float)[:, None]
            tot = _team_totals(vals, tidx, n_teams)
            return team_cats({s: tot[:, IDX[s]] for s in STATS})

        proj = {name: expected(name) for name in point_systems}

        win_p = {}
        if pools is not None and all(pools.get(k) is not None for k in {v[2] for v in prob_systems.values()}):
            n = len(w)
            U = rng.random((n, D, len(STATS)))
            B = rng.random((n, D))
            for name, (m, pn, pk) in prob_systems.items():
                pp = np.ones(n) if pn is None else p[pn].loc[w.index].to_numpy(float)
                smp = _sample_system(mu[m].loc[w.index, STATS].to_numpy(float), pp, pools[pk], U, B)
                tot = {s: _team_totals(v, tidx, n_teams) for s, v in smp.items()}  # (T, D)
                win_p[name] = team_cats(tot)  # (T, D, 9)

        for _ in range(mc["pairings_per_week"]):
            order = rng.permutation(n_teams)
            for i in range(0, n_teams, 2):
                a, b = int(order[i]), int(order[i + 1])
                pts = cat_points(act[a], act[b])
                if pts == 4.5:
                    continue
                y = float(pts > 4.5)
                rec = {"week": week, "y": y}
                for name, pc in proj.items():
                    pr = cat_points(pc[a], pc[b])
                    rec[f"{name}_winner_correct"] = 0.5 if pr == 4.5 else float((pr > 4.5) == (y == 1.0))
                    rec[f"{name}_cat_correct"] = float(np.mean(
                        np.sign(pc[a] - pc[b]) == np.sign(act[a] - act[b])
                    ))
                for name, cats in win_p.items():
                    cp = cat_points(cats[a], cats[b])
                    pa = float(np.mean(cp > 4.5) + 0.5 * np.mean(cp == 4.5))
                    rec[f"{name}_p"] = pa
                records.append(rec)
    return pd.DataFrame(records)


def _prob_scores(sim, name):
    p, y = sim[f"{name}_p"].to_numpy(), sim["y"].to_numpy()
    return {
        "acc": np.where(p == 0.5, 0.5, ((p > 0.5) == (y == 1.0)).astype(float)),
        "brier": (p - y) ** 2,
        "logloss": -(y * np.log(np.clip(p, 1e-3, 1 - 1e-3)) + (1 - y) * np.log(np.clip(1 - p, 1e-3, 1 - 1e-3))),
    }


def summarize(sim, point_models, prob_models, baseline, n_boot=1000, seed=0):
    """Point accuracy and probabilistic scores with week-clustered bootstrap CIs
    (matchups in a week share players, so resampling is by week)."""
    cols = {}
    for m in point_models:
        cols[f"{m}|winner"] = sim[f"{m}_winner_correct"].to_numpy()
        cols[f"{m}|cat"] = sim[f"{m}_cat_correct"].to_numpy()
    for m in prob_models:
        for k, v in _prob_scores(sim, m).items():
            cols[f"{m}|p_{k}"] = v
    frame = pd.DataFrame(cols)
    frame["week"] = sim["week"].to_numpy()
    g = frame.groupby("week")
    sums, counts = g.sum(), g.size()
    rng = np.random.default_rng(seed)
    n = len(sums)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(n, n)
        boots.append(sums.iloc[pick].sum() / counts.iloc[pick].sum())
    boots = pd.DataFrame(boots)
    point = []
    for m in point_models:
        c, bc = f"{m}|winner", f"{baseline}|winner"
        d = boots[c] - boots[bc]
        point.append({
            "model": m, "matchups": len(sim), "winner_accuracy": frame[c].mean(),
            "winner_ci_lo": boots[c].quantile(0.025), "winner_ci_hi": boots[c].quantile(0.975),
            "vs_baseline_pp": 100 * (frame[c].mean() - frame[bc].mean()),
            "vs_baseline_ci_lo_pp": 100 * d.quantile(0.025), "vs_baseline_ci_hi_pp": 100 * d.quantile(0.975),
            "category_accuracy": frame[f"{m}|cat"].mean(),
        })
    prob = []
    for m in prob_models:
        rec = {"model": m, "matchups": len(sim)}
        for k in ("brier", "logloss", "acc"):
            c, bc = f"{m}|p_{k}", f"{baseline}|p_{k}"
            d = boots[c] - boots[bc]
            rec[k] = frame[c].mean()
            rec[f"{k}_vs_A"] = frame[c].mean() - frame[bc].mean()
            rec[f"{k}_vs_A_lo"], rec[f"{k}_vs_A_hi"] = d.quantile(0.025), d.quantile(0.975)
        prob.append(rec)
    return pd.DataFrame(point), pd.DataFrame(prob)


def prob_reliability(sim, model, bins=10):
    p, y = sim[f"{model}_p"].to_numpy(), sim["y"].to_numpy()
    b = np.minimum((p * bins).astype(int), bins - 1)
    rows = []
    for k in range(bins):
        m = b == k
        if m.sum():
            rows.append({"bin": f"{k / bins:.1f}-{(k + 1) / bins:.1f}", "n": int(m.sum()),
                         "mean_pred": float(p[m].mean()), "observed": float(y[m].mean())})
    return pd.DataFrame(rows)
