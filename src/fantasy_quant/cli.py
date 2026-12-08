import argparse
import logging

from .config import load_config


def main(argv=None):
    p = argparse.ArgumentParser(prog="fantasy_quant")
    p.add_argument("command", choices=["fetch", "run", "all", "export-sql", "refresh", "project", "score"])
    p.add_argument("--config", default=None)
    p.add_argument("--force", action="store_true", help="re-download cached seasons")
    p.add_argument("--date", default=None, help="project: as-of date YYYY-MM-DD (default: today, US Eastern)")
    p.add_argument("--days", type=int, default=None, help="project: horizon in days")
    p.add_argument("--replay", action="store_true",
                   help="project/score: replay on cached data (schedule taken from cache, logs under forward/replay)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)

    if args.command in ("fetch", "all"):
        from .data.fetch import fetch_all
        fetch_all(cfg, force=args.force)
    if args.command == "export-sql":
        from .data.fetch import load_player_games
        from .data.sql_sink import export_frame
        export_frame(load_player_games(cfg), "nba_player_game_logs")
    if args.command == "refresh":
        from .data.fetch import refresh_live
        refresh_live(cfg)
    if args.command in ("project", "score"):
        _forward(args, cfg)
    if args.command in ("run", "all"):
        from .pipeline import run_pipeline
        run_pipeline(cfg)


def _forward(args, cfg):
    import pandas as pd

    from . import forward
    from .config import resolve
    from .data.fetch import fetch_schedule, live_season, load_all_games, nba_date, schedule_from_games

    fdir = resolve(cfg, cfg["forward"]["dir"]) / ("replay" if args.replay else "")
    raw = load_all_games(cfg)
    if args.command == "project":
        today = nba_date()
        as_of = pd.Timestamp(args.date) if args.date else today
        days = args.days if args.days is not None else cfg["forward"]["horizon_days"]
        if days < 1:
            raise SystemExit("--days must be positive")
        if not args.replay and as_of != today:
            raise SystemExit("Live projections must use today's NBA date; use --replay for historical dates")
        sched = schedule_from_games(raw) if args.replay else fetch_schedule(live_season(cfg, today))
        pools = forward.load_pools(resolve(cfg, cfg["output"]["results_dir"]) / "pools.json")
        try:
            forward.project(cfg, raw, sched, as_of, days, fdir / "projections", pools, replay=args.replay)
        except FileExistsError as e:
            logging.getLogger(__name__).info("%s", e)
    else:
        rows, summary = forward.score(raw, fdir / "projections", replay=args.replay)
        forward.write_scorecard(summary, fdir / "SCORECARD.md", replay=args.replay)
        if len(rows):
            rows.to_csv(fdir / "scored.csv", index=False)
        logging.getLogger(__name__).info("scorecard: %s", {k: v for k, v in summary.items() if k.startswith("n_")})


if __name__ == "__main__":
    main()
