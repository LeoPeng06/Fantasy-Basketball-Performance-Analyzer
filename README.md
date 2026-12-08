# Fantasy Basketball Projection Model (9-category)

A reproducible, point-in-time, walk-forward-backtested projection model for a 12-team
9-category league (PTS, REB, AST, STL, BLK, 3PM, FG%, FT%, TO). It compares the original
"last-10-game average" projection against a season-to-date average, a tuned EWMA, ridge
regression and gradient boosting, and adds availability (will he play?), calibrated
prediction intervals, probabilistic matchup scoring, and a live forward test.

Every number in the results section below is written by `python -m fantasy_quant run`
(the same text is in `results/RESULTS.md`, with raw tables in `results/*.csv`). Nothing is
typed in by hand.

## Reproduce everything

```bash
make setup        # venv + dependencies
make reproduce    # pytest -> download/cache data -> backtest -> results/ + this README's results block
```

Individual steps: `make test`, `make fetch`, `make run`, `make forward` (project + score). Config lives in `config.yaml`.
Offline reruns need only the cached parquet files in `data/raw/` (committed, so the
backtest needs no network); `data/raw/meta.json` records which source produced each season.

## What the code does

| Stage | Module | Notes |
|---|---|---|
| Data | `src/fantasy_quant/data/fetch.py` | Regular-season player game logs, 4 seasons. Tries `nba_api` (`LeagueGameLog`), falls back to the official `data.nba.com` v2015 box-score feed. Cached per season as parquet. |
| Panel | `panel.py` | Uses prior appearances to infer roster slots and label missed games; also appends scheduled games for the forward test. |
| Features | `features.py` | Point-in-time: player state after each played game is attached with a strict as-of join (only games dated before the row). Includes availability features (play rates, miss streak). |
| Baselines/models | `baselines.py`, `models.py` | A: last-10 mean. B: season-to-date mean. EWMA (half-life tuned per stat). Ridge and `HistGradientBoostingRegressor`, one model per stat, plus minutes as a target. |
| Availability | `availability.py` | P(play): trailing play rate vs logistic regression vs gradient-boosted classifier, scored with Brier, log loss, AUC and a reliability table. |
| Uncertainty | `uncertainty.py` | Empirical conformal-style intervals: out-of-sample residual quantiles from earlier blocks, bucketed by predicted mean. Scored by coverage and pinball loss. |
| Backtest | `backtest.py` | Walk-forward: refit on all games strictly before each (at most 4-week, within-season) block, predict, roll forward. Warmup-season blocks only build the residual pools. |
| Metrics | `metrics.py` | MAE/RMSE per category, % improvement vs Baseline A. |
| Matchups | `matchups.py` | Simulated head-to-head weeks with pre-week rosters and rolling pregame projections: point winner accuracy plus Monte Carlo win probabilities scored with Brier/log loss. |
| Forward test | `forward.py`, `.github/workflows/forward-test.yml` | `project` logs immutable, timestamped projections before games; `score` joins them to actuals into `forward/SCORECARD.md`. |
| Optional SQL | `data/sql_sink.py`, `legacy_sql_pipeline/` | The modeling pipeline never touches a database. |

Features (all from information available before tip-off):
- Per-minute rates (EWM/rolling sum of the stat divided by the same for minutes) at several half-lives/windows, plus season-to-date rates, for every stat.
- Projected minutes (EWM minutes), minutes volatility, and a starter proxy (share of the last 10 games the player was in his team's top 5 in minutes; the feeds have no true starter flag).
- Opponent context: opponent pace and what the opponent allowed per 100 possessions in each stat, relative to the league, from prior games only.
- Team/opponent rest days, back-to-back flags, home/away, days since the player's last game.
- FG% and FT% are never modelled directly: makes and attempts are projected separately and divided.

## Live forward test

```bash
make forward                                   # refresh live data, log projections, score finished games
python -m fantasy_quant project --days 3       # live, starting today (US Eastern)
python -m fantasy_quant project --replay --date 2024-12-02    # offline rehearsal on cached data
python -m fantasy_quant score --replay
```

`project` trains on games dated strictly before the as-of date and writes `forward/projections/proj_<date>.csv`
(P(play), HGB and last-10 projections, quantiles, git hash, data cutoff, UTC generation time and scheduled tip-off).
It refuses to overwrite an existing log or backdate a live run. `score` writes `forward/SCORECARD.md` and rejects
live logs without valid pre-tip-off timestamps. Replay logs and scorecards are kept separately.

The live season rolls over in July unless overridden in `config.yaml`. `refresh` rejects empty or incomplete responses
without replacing the existing cache. Live runs require access to an NBA results feed and the timestamped schedule;
some networks block these endpoints. The checked-in workflow is configured to run daily when enabled on GitHub.

## Honest limitations

- Roster slots are inferred from a player's latest appearance, which must be among that team's most recent games. This can temporarily assign a traded or cut player to his old team, or omit a player returning from a long absence. Appearances outside the inferred roster update player history but are not forecastable slots. The missed-game rate is not league-wide, and the no-availability baseline is weak because it assumes every forecastable game is played.
- The DNP rate includes coach's decisions, load management and two-way assignments that no feed here labels; no injury-report or inactive-list data is used.
- Matchup win probabilities sample each stat independently; correlation between stats is ignored. The reliability table shows how well that holds up.
- The starter flag is only a proxy (top-5 minutes share).
- Forward-test replay (`--replay`) reuses pools fitted on the full backtest, so it checks plumbing and the no-future-data rule, not out-of-sample performance. Only the live logs under `forward/projections/` count as a track record.
- Matchup rosters are simulated before the week, not your real league's rosters. Totals and matchup probabilities use rolling pregame inputs and are not start-of-week forecasts. Actual matchup totals still include unanticipated appearances by drafted players.
- No betting-market, injury-report or lineup data is used.
- The `data.nba.com` feed used for the cached data has no box scores for 2022-02-02 to 2022-03-21 (307 games of 2021-22). That season is only training history; tuning uses 2022-23 and scoring starts in 2023-24. `python -m fantasy_quant fetch --force` on a network where `stats.nba.com` is reachable fills the gap.
- Ridge/EWMA hyperparameters are small grids tuned on 2022-23 only; scored seasons are never used for tuning. Gradient boosting uses fixed settings from `config.yaml`.

## Correctness checks (`make test`)

- `tests/test_no_leakage.py`: corrupts outcomes and played/DNP flags from a cutoff onward and checks that earlier features are unchanged. A separate regression test rebuilds the panel after adding a future transfer.
- `tests/test_metrics.py`: hand-computed MAE/RMSE, sign of % improvement, attempt-weighted FG%/FT% handling.
- `tests/test_sql_bug.py`: reproduces the AND/OR precedence bug on SQLite and checks the fix.
- `tests/test_uncertainty.py`: hand-computed pinball/Brier/log loss, coverage on fresh data, sampler vs quantiles.
- `tests/test_forward.py`: verifies forecast cutoffs, append-only logs, rejection of late or unverifiable forecasts, and cache preservation when a feed fails.
- `tests/test_pipeline_smoke.py`: end-to-end walk-forward on synthetic data; asserts training data is always strictly earlier than the predicted block.

## Bugs found in the original code (`legacy_sql_pipeline/`, formerly `src/data/`)

Fixed:
1. `generate_projections.py`: `home_team IN (...) OR away_team IN (...) AND is_active = 1`. `AND` binds tighter than `OR`, so inactive players were returned.
2. The same query joined `player_game_stats` to `games`, returning every player who ever appeared in a game involving either team (including opponents and former players) instead of players on the two teams. It now selects active players by `players.team`.
3. `pyodbc`/`dotenv` were imported at module load, so the module could not be imported without a SQL Server driver.

Found, not fixed (they need schema decisions on your database):
4. `calculate_fantasy_points.py` and `generate_projections.py` use `player_game_stats.fantasy_points` and `player_game_stat_id`; `sql/` defines `stat_id` and a separate `fantasy_points` table.
5. The projection `INSERT` targets `player_projections(game_id, projected_fantasy_points)`, which do not exist in the schema (it has `projection_date`, `projected_standard_points`).
6. `players.is_active` is inserted by `ingest_players_new.py` but is absent from every schema file.
7. The fantasy-points formula adds `(3PM - 3PA) * 0.5` on top of `(FGM - FGA) * 0.5`, double-penalising missed threes. The old README called this "PPR" (a football term) and described exponential smoothing and a folder layout that never existed; the code was a plain 10-game average.
8. Reruns insert duplicate projections (no upsert), per-player queries are N+1, and `minutes_played` is `INT` although the API returns fractional/`MM:SS` minutes.

## Results

<!-- RESULTS:START -->
_Auto-generated by `python -m fantasy_quant run`. Do not edit by hand._

**Data**: 4 regular seasons (2021-22, 2022-23, 2023-24, 2024-25), 98,234 player-games across 4,613 games (source: nba_cdn). Seasons up to 2022-23 are training history/tuning only. **Scored**: 51,623 player-game slots (39,001 played, 24.5% missed), 545 players, 2023-10-24 to 2025-04-13 (rows with >=10 prior games and >=15 min/game over the last 10 played games).

## 1. Game-level projections, conditional on the player playing
MAE, lower is better. FG% and FT% are projected as makes and attempts separately and compared as ratios, weighted by actual attempts.

| Category | A_last10 | B_season_to_date | EWMA | Ridge | HGB |
|---|---|---|---|---|---|
| PTS | 5.128 | 5.084 | 5.014 | 4.937 | 4.958 |
| REB | 2.052 | 2.034 | 2.007 | 1.985 | 1.988 |
| AST | 1.525 | 1.501 | 1.489 | 1.475 | 1.476 |
| STL | 0.781 | 0.771 | 0.757 | 0.753 | 0.757 |
| BLK | 0.578 | 0.573 | 0.568 | 0.568 | 0.577 |
| 3PM | 1.001 | 0.983 | 0.974 | 0.975 | 0.976 |
| FG% | 0.1226 | 0.1211 | 0.1198 | 0.1175 | 0.1185 |
| FT% | 0.1743 | 0.1739 | 0.1663 | 0.1678 | 0.1694 |
| TO | 0.994 | 0.984 | 0.969 | 0.951 | 0.956 |

MAE improvement vs Baseline A (last-10 average):

| Category | B_season_to_date | EWMA | Ridge | HGB |
|---|---|---|---|---|
| PTS | +0.9% | +2.2% | +3.7% | +3.3% |
| REB | +0.9% | +2.2% | +3.2% | +3.1% |
| AST | +1.5% | +2.4% | +3.3% | +3.2% |
| STL | +1.3% | +3.2% | +3.6% | +3.1% |
| BLK | +0.8% | +1.6% | +1.6% | +0.1% |
| 3PM | +1.8% | +2.7% | +2.5% | +2.5% |
| FG% | +1.2% | +2.3% | +4.1% | +3.4% |
| FT% | +0.2% | +4.6% | +3.7% | +2.8% |
| TO | +1.0% | +2.5% | +4.3% | +3.8% |

Minutes (the projected-minutes target):

| Model | MAE | RMSE | MAE vs A |
|---|---|---|---|
| A_last10 | 4.936 | 6.454 | +0.0% |
| B_season_to_date | 5.129 | 6.715 | -3.9% |
| EWMA | 4.743 | 6.203 | +3.9% |
| Ridge | 4.692 | 6.110 | +5.0% |
| HGB | 4.692 | 6.088 | +5.0% |

## 2. Availability: will the player play?
Scored on eligible roster slots inferred from prior appearances, including DNPs and injuries. `play_rate10` is the trailing 10-game play rate.

| Model | Brier | Log loss | AUC | Mean pred | Base rate |
|---|---|---|---|---|---|
| play_rate10 | 0.1337 | 0.4481 | 0.821 | 0.769 | 0.755 |
| Logistic | 0.1027 | 0.3463 | 0.876 | 0.765 | 0.755 |
| HGB | 0.0931 | 0.3209 | 0.883 | 0.747 | 0.755 |

HGB reliability (predicted vs observed play frequency):

| P(play) bin | n | Predicted | Observed |
|---|---|---|---|
| 0.00-0.20 | 6,077 | 0.083 | 0.079 |
| 0.20-0.40 | 3,247 | 0.291 | 0.293 |
| 0.40-0.60 | 2,708 | 0.491 | 0.512 |
| 0.60-0.80 | 3,328 | 0.720 | 0.792 |
| 0.80-0.90 | 8,392 | 0.866 | 0.876 |
| 0.90-0.95 | 20,431 | 0.928 | 0.933 |
| 0.95-1.00 | 7,440 | 0.960 | 0.957 |

## 3. Weekly player-level totals including missed games (a DNP counts as 0)
These totals aggregate rolling pregame projections. Later games can use earlier results from the same week; this is not a forecast made on Monday.
Systems without `+` assume the player plays every scheduled game (the legacy assumption). `+playrate` multiplies by the trailing play rate; `+avail` by a model of P(play). MAE:

| Category | A_last10 | B_season_to_date | EWMA | Ridge | HGB | A+playrate | Ridge+avail | HGB+avail |
|---|---|---|---|---|---|---|---|---|
| PTS | 15.661 | 15.221 | 15.316 | 14.154 | 14.449 | 11.913 | 10.021 | 9.547 |
| REB | 6.079 | 5.936 | 5.905 | 5.508 | 5.537 | 4.580 | 3.903 | 3.692 |
| AST | 4.140 | 3.982 | 4.016 | 3.783 | 3.842 | 3.155 | 2.709 | 2.604 |
| STL | 1.620 | 1.589 | 1.572 | 1.525 | 1.538 | 1.309 | 1.207 | 1.171 |
| BLK | 1.158 | 1.138 | 1.134 | 1.085 | 1.118 | 0.951 | 0.890 | 0.878 |
| 3PM | 2.293 | 2.235 | 2.242 | 2.150 | 2.186 | 1.838 | 1.665 | 1.607 |
| FG% | 0.0705 | 0.0699 | 0.0680 | 0.0698 | 0.0694 | 0.0704 | 0.0698 | 0.0694 |
| FT% | 0.1086 | 0.1081 | 0.1040 | 0.1063 | 0.1095 | 0.1083 | 0.1062 | 0.1094 |
| TO | 2.349 | 2.318 | 2.284 | 2.177 | 2.234 | 1.824 | 1.638 | 1.573 |

MAE improvement vs Baseline A:

| Category | B_season_to_date | EWMA | Ridge | HGB | A+playrate | Ridge+avail | HGB+avail |
|---|---|---|---|---|---|---|---|
| PTS | +2.8% | +2.2% | +9.6% | +7.7% | +23.9% | +36.0% | +39.0% |
| REB | +2.3% | +2.9% | +9.4% | +8.9% | +24.7% | +35.8% | +39.3% |
| AST | +3.8% | +3.0% | +8.6% | +7.2% | +23.8% | +34.6% | +37.1% |
| STL | +1.9% | +2.9% | +5.9% | +5.0% | +19.2% | +25.5% | +27.7% |
| BLK | +1.7% | +2.0% | +6.3% | +3.4% | +17.9% | +23.1% | +24.1% |
| 3PM | +2.5% | +2.2% | +6.2% | +4.6% | +19.8% | +27.4% | +29.9% |
| FG% | +0.9% | +3.7% | +1.0% | +1.6% | +0.2% | +1.0% | +1.7% |
| FT% | +0.4% | +4.2% | +2.1% | -0.8% | +0.2% | +2.2% | -0.8% |
| TO | +1.3% | +2.8% | +7.3% | +4.9% | +22.3% | +30.3% | +33.0% |

## 4. Calibrated uncertainty (conditional on playing)
Intervals are the projection plus out-of-sample empirical error quantiles from earlier walk-forward blocks, bucketed by the size of the projection. Nominal coverage is 80% (10th-90th percentile) and 50% (25th-75th). Pinball loss is the mean over the 10/25/50/75/90th percentiles.

| Model | Target | 80% cov | 50% cov | 80% width | Pinball |
|---|---|---|---|---|---|
| A_last10 | pts | 80.2% | 50.2% | 16.27 | 1.768 |
| A_last10 | reb | 80.7% | 51.4% | 6.46 | 0.706 |
| A_last10 | ast | 81.3% | 52.5% | 4.73 | 0.520 |
| A_last10 | stl | 90.7% | 62.5% | 2.15 | 0.244 |
| A_last10 | blk | 91.2% | 75.8% | 1.53 | 0.175 |
| A_last10 | tpm | 82.8% | 56.1% | 3.03 | 0.338 |
| A_last10 | tov | 86.3% | 57.5% | 2.99 | 0.329 |
| A_last10 | fgm | 80.7% | 51.3% | 6.29 | 0.681 |
| A_last10 | fga | 80.1% | 50.6% | 9.64 | 1.059 |
| A_last10 | ftm | 84.6% | 54.1% | 4.32 | 0.490 |
| A_last10 | fta | 83.8% | 55.0% | 5.23 | 0.588 |
| A_last10 | minutes | 80.3% | 50.3% | 16.00 | 1.743 |
| HGB | pts | 79.7% | 49.9% | 15.71 | 1.715 |
| HGB | reb | 79.8% | 49.7% | 6.33 | 0.689 |
| HGB | ast | 79.8% | 49.8% | 4.67 | 0.506 |
| HGB | stl | 79.8% | 49.9% | 2.07 | 0.239 |
| HGB | blk | 80.4% | 52.2% | 1.51 | 0.170 |
| HGB | tpm | 80.3% | 52.4% | 3.01 | 0.328 |
| HGB | tov | 79.8% | 49.8% | 2.98 | 0.318 |
| HGB | fgm | 79.8% | 49.8% | 6.11 | 0.660 |
| HGB | fga | 79.6% | 50.0% | 9.30 | 1.025 |
| HGB | ftm | 80.1% | 50.2% | 4.27 | 0.476 |
| HGB | fta | 80.0% | 50.3% | 5.11 | 0.572 |
| HGB | minutes | 80.0% | 50.0% | 14.90 | 1.648 |

## 5. Simulated 12-team 9-cat head-to-head (missed games count as zero)
Rosters are locked before the week. Projections are updated before each game, then aggregated; the simulated win probabilities are not available at the start of the week.
Point projection: how often is the projected winner right?

| System | Matchups | Winner accuracy (95% CI) | vs A (pp, 95% CI) | Per-category accuracy |
|---|---|---|---|---|
| A_last10 | 5,809 | 60.6% (57.3-63.9) | +0.00 (+0.00 to +0.00) | 68.6% |
| B_season_to_date | 5,809 | 61.2% (58.4-64.0) | +0.59 (-1.94 to +3.14) | 68.4% |
| EWMA | 5,809 | 59.6% (56.7-62.7) | -0.96 (-3.30 to +1.38) | 68.8% |
| Ridge | 5,809 | 63.7% (60.3-67.1) | +3.15 (+0.23 to +6.03) | 69.8% |
| HGB | 5,809 | 62.1% (58.8-65.3) | +1.48 (-0.98 to +4.12) | 69.1% |
| A+playrate | 5,809 | 68.5% (65.6-71.6) | +7.97 (+4.77 to +11.39) | 73.0% |
| Ridge+avail | 5,809 | 72.5% (69.7-75.2) | +11.96 (+7.91 to +16.18) | 75.1% |
| HGB+avail | 5,809 | 73.4% (70.5-76.4) | +12.86 (+8.88 to +17.07) | 76.3% |

Probabilistic: Monte Carlo win probabilities from the calibrated distributions (stats sampled independently). Lower Brier/log loss is better; the interval is the week-clustered bootstrap of the difference vs A.

| System | Brier | vs A (95% CI) | Log loss | vs A (95% CI) | Accuracy |
|---|---|---|---|---|---|
| A_last10 | 0.2381 | +0.0000 (+0.0000 to +0.0000) | 0.6861 | +0.0000 (+0.0000 to +0.0000) | 63.0% |
| A+playrate | 0.2004 | -0.0377 (-0.0546 to -0.0210) | 0.5940 | -0.0921 (-0.1376 to -0.0473) | 69.6% |
| HGB+avail | 0.1659 | -0.0723 (-0.0897 to -0.0554) | 0.4982 | -0.1878 (-0.2310 to -0.1448) | 75.2% |

HGB+avail win-probability reliability:

| Predicted bin | n | Mean predicted | Observed win rate |
|---|---|---|---|
| 0.0-0.1 | 472 | 0.051 | 0.044 |
| 0.1-0.2 | 571 | 0.148 | 0.126 |
| 0.2-0.3 | 575 | 0.248 | 0.245 |
| 0.3-0.4 | 578 | 0.349 | 0.332 |
| 0.4-0.5 | 629 | 0.445 | 0.464 |
| 0.5-0.6 | 625 | 0.552 | 0.562 |
| 0.6-0.7 | 623 | 0.648 | 0.665 |
| 0.7-0.8 | 580 | 0.748 | 0.769 |
| 0.8-0.9 | 635 | 0.850 | 0.866 |
| 0.9-1.0 | 521 | 0.949 | 0.962 |

Differences whose 95% interval spans 0 are not statistically distinguishable at this sample size.

Tuned on the warmup season only: EWMA half-lives (games) `{'pts': 8, 'reb': 8, 'ast': 8, 'stl': 30, 'blk': 20, 'tpm': 12, 'tov': 12, 'fgm': 8, 'fga': 5, 'ftm': 12, 'fta': 12, 'minutes': 3}`; ridge alphas `{'pts': 10, 'reb': 100, 'ast': 100, 'stl': 1000, 'blk': 100, 'tpm': 10, 'tov': 100, 'fgm': 10, 'fga': 10, 'ftm': 1000, 'fta': 1000, 'minutes': 10}`; 127 features (17 for availability).
<!-- RESULTS:END -->
