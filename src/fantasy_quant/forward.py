"""Live forward test: freeze the model, log projections BEFORE games, score them against actuals later.

`project` writes one immutable file per as-of date (forward/projections/proj_YYYY-MM-DD.csv); it refuses to
overwrite. Everything is trained only on games dated strictly before the as-of date, and each row records the
git hash and data cutoff. `score` joins the logs to actual results and writes forward/SCORECARD.md.
The same code runs in replay mode on the cached data (as-of in the past) so it can be verified offline.
"""
import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import baselines, models
from .availability import classification_metrics, fit_proba, make_hgb_clf
from .backtest import eligible_mask
from .features import TARGETS, build_features, feature_columns
from .panel import add_upcoming, build_panel
from .uncertainty import from_json

log = logging.getLogger(__name__)
COUNTING = ["pts", "reb", "ast", "stl", "blk", "tpm", "tov", "minutes"]


def git_hash():
    try:
        return subprocess.run(["git", "--no-pager", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parents[2]).stdout.strip()
    except Exception:
        return "unknown"


def load_pools(path):
    raw = json.loads(Path(path).read_text())
    return {pk: {s: from_json(d) for s, d in v.items()} for pk, v in raw.items()}


def project(cfg, raw, schedule, as_of, days, out_dir, pools, *, replay=False):
    """Write projections for scheduled games in [as_of, as_of + days). Returns the DataFrame (or None)."""
    as_of = pd.Timestamp(as_of).normalize()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"proj_{as_of.date()}.csv"
    if path.exists():
        raise FileExistsError(f"{path} already exists; projection logs are append-only")
    hist = raw[raw["game_date"] < as_of]
    window = schedule[(schedule["game_date"] >= as_of) & (schedule["game_date"] < as_of + pd.Timedelta(days=days))].copy()
    if not replay:
        window["tipoff_utc"] = pd.to_datetime(window["tipoff_utc"], utc=True, errors="coerce")
        window = window[(window["tipoff_utc"] > datetime.now(timezone.utc)) & ~window["game_id"].isin(raw["game_id"])]
    if window.empty or hist.empty:
        log.info("no scheduled games in window starting %s", as_of.date())
        return None

    panel = add_upcoming(build_panel(hist), window)
    df = build_features(panel, cfg)
    feat_cols = feature_columns(df)
    elig = eligible_mask(df, cfg)
    train = df[elig & df["forecastable"] & df["played"].notna()]
    up = df[elig & df["played"].isna()]
    if up.empty:
        return None
    bc = cfg["backtest"]
    mu = models.fit_predict(lambda s: models.make_hgb(bc["hgb"], bc["seed"]), train[train["played"] == 1.0], up, feat_cols)
    mu["fgm"], mu["ftm"] = np.minimum(mu["fgm"], mu["fga"]), np.minimum(mu["ftm"], mu["fta"])
    p_hgb = fit_proba(make_hgb_clf(bc["hgb_clf"], bc["seed"]), train, up)
    base = baselines.last10(up)

    out = up[["game_id", "game_date", "season", "player_id", "player_name", "team", "opp", "is_home"]].copy()
    out.insert(0, "as_of", as_of.date().isoformat())
    out["data_cutoff"] = hist["game_date"].max().date().isoformat()
    out["git_hash"] = git_hash()
    out["p_play"] = p_hgb.to_numpy()
    out["p_playrate10"] = up["play_rate10"].fillna(train["played"].mean()).clip(0.01, 0.99).to_numpy()
    for s in TARGETS:
        out[f"hgb_{s}"] = mu[s].to_numpy()
        out[f"a_{s}"] = base[s].to_numpy()
        q = pools["HGB"][s].quantiles(mu[s].to_numpy(), qs=[0.1, 0.5, 0.9])
        out[f"q10_{s}"], out[f"q50_{s}"], out[f"q90_{s}"] = (np.maximum(q[:, j], 0) for j in range(3))
    out = out.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
    if not replay:
        out = out.merge(window[["game_id", "team", "tipoff_utc"]], on=["game_id", "team"], validate="many_to_one")
    generated = datetime.now(timezone.utc)
    if not replay:
        out = out.loc[out["tipoff_utc"] > generated].copy()
        if out.empty:
            log.info("all games in the projection window have tipped off")
            return None
    out["replay"] = replay
    out["generated_at_utc"] = generated.isoformat()
    with path.open("x") as handle:
        out.to_csv(handle, index=False)
    log.info("wrote %d projections for %d games to %s", len(out), out["game_id"].nunique(), path)
    return out


def load_projections(proj_dir, *, replay=False):
    files = sorted(Path(proj_dir).glob("proj_*.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f, parse_dates=["game_date", "as_of"], dtype={"game_id": str, "git_hash": str}) for f in files], ignore_index=True)
    df = df[df["as_of"] <= df["game_date"]]
    if replay:
        if "replay" in df:
            df = df[df["replay"].ne(False)]
        df = df.sort_values("as_of")
    else:
        if not {"tipoff_utc", "generated_at_utc", "replay"}.issubset(df.columns):
            return df.iloc[:0]
        generated = pd.to_datetime(df["generated_at_utc"], utc=True, errors="coerce", format="mixed")
        tipoff = pd.to_datetime(df["tipoff_utc"], utc=True, errors="coerce", format="mixed")
        df = df.loc[df["replay"].eq(False) & (generated < tipoff)].assign(
            generated_at_utc=generated
        ).sort_values("generated_at_utc")
    return df.drop_duplicates(["game_id", "player_id"], keep="last").reset_index(drop=True)


def score(raw, proj_dir, *, replay=False):
    """Join logged projections to actuals. Returns (scored rows, summary dict); unfinished games are skipped."""
    proj = load_projections(proj_dir, replay=replay)
    if proj.empty:
        return proj, {"n_rows": 0}
    done = proj[proj["game_id"].isin(set(raw["game_id"]))]
    if done.empty:
        return done, {"n_rows": 0, "n_logged": int(len(proj))}
    keys = ["game_id", "player_id", "team"]
    act = raw[keys + TARGETS].assign(played=1.0)
    d = done.merge(act, on=keys, how="left", validate="many_to_one")
    d["played"] = d["played"].fillna(0.0)
    pl = d[d["played"] == 1.0]
    s = {"n_logged": int(len(proj)), "n_rows": int(len(d)), "n_games": int(d["game_id"].nunique()), "n_played": int(len(pl)),
         "first_game": str(d["game_date"].min().date()), "last_game": str(d["game_date"].max().date()),
         "git_hashes": sorted(proj["git_hash"].unique().tolist())}
    s["availability"] = {
        "HGB": classification_metrics(d["played"], d["p_play"]),
        "play_rate10": classification_metrics(d["played"], d["p_playrate10"]),
    }
    s["mae"] = {t: {"HGB": float((pl[f"hgb_{t}"] - pl[t]).abs().mean()), "A_last10": float((pl[f"a_{t}"] - pl[t]).abs().mean())}
                for t in COUNTING}
    s["coverage80"] = {t: float(((pl[t] >= pl[f"q10_{t}"]) & (pl[t] <= pl[f"q90_{t}"])).mean()) for t in COUNTING}
    return d, s


def write_scorecard(summary, path, replay=False):
    if summary.get("n_rows", 0) == 0:
        text = "# Forward test scorecard\n\nNo logged projections have been scored yet.\n"
    else:
        a = summary["availability"]
        lines = [
            "# Forward test scorecard", "",
            "_Auto-generated by `python -m fantasy_quant score --replay` from cached games._" if replay else
            "_Auto-generated by `python -m fantasy_quant score`. Only logs timestamped before scheduled tip-off are scored._", "",
            f"- Scored {summary['n_rows']:,} player-game projections over {summary['n_games']} games "
            f"({summary['first_game']} to {summary['last_game']}); {summary['n_played']:,} played.",
            f"- Model versions (git hash) in the log: {', '.join(summary['git_hashes'])}", "",
            "| Availability | Brier | Log loss | AUC |", "|---|---|---|---|",
            *[f"| {k} | {v['brier']:.4f} | {v['log_loss']:.4f} | {v['auc']:.3f} |" for k, v in a.items()], "",
            "| Target (played games) | MAE HGB | MAE last-10 | 80% interval coverage |", "|---|---|---|---|",
            *[f"| {t} | {m['HGB']:.3f} | {m['A_last10']:.3f} | {100 * summary['coverage80'][t]:.1f}% |" for t, m in summary["mae"].items()], "",
            "Small samples are noisy; treat these numbers as meaningful only after several weeks of logs.",
        ]
        text = "\n".join(lines) + "\n"
    if replay:
        text = text.replace("\n", "\n\n> REPLAY on cached data: pools use later data, so this checks plumbing only, not performance.\n", 1)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text)
