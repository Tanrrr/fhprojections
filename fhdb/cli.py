"""fhdb fetch | build | validate"""
import argparse
import logging
from datetime import date, datetime, timezone
from pathlib import Path

from fhdb import fetch, moneypuck

log = logging.getLogger("fhdb")


def current_season(today: date) -> int:
    start = today.year if today.month >= 9 else today.year - 1
    return start * 10000 + start + 1


def seasons_between(first: int, last: int) -> list[int]:
    return [y * 10000 + y + 1 for y in range(first // 10000, last // 10000 + 1)]


def cmd_fetch(args) -> int:
    root = Path(args.root)
    today = date.today()
    cur = current_season(today)
    if args.all:
        seasons = seasons_between(fetch.FIRST_SEASON, cur)[::-1]  # newest first: most relevant to current players
    elif args.since_last:
        seasons = [cur]
    else:
        seasons = [args.season]
    fetched_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    failures = 0
    for season in seasons:
        refs = fetch.fetch_schedule(season, root, fetched_at)
        if season == cur:
            fetch.fetch_rosters(root, season, fetched_at)
        todo = fetch.games_to_fetch(refs, root, today, cur)
        log.info("season %s: %d games, %d to fetch", season, len(refs), len(todo))
        for i, ref in enumerate(todo, 1):
            try:
                fetch.fetch_game(ref, root, fetched_at)
            except RuntimeError as e:
                failures += 1
                log.error("game %s failed: %s", ref.game_id, e)
            if i % 100 == 0:
                log.info("  %d/%d", i, len(todo))
        ids = set().union(*(fetch.roster_ids(root, r) for r in refs if r.final)) if refs else set()
        fetch.fetch_players(ids, root, fetched_at, refresh=ids if season == cur else set())
        try:
            moneypuck.fetch_season(season // 10000, root, fetched_at)
        except (RuntimeError, OSError, ValueError) as e:
            log.error("moneypuck %s failed: %s", season, e)
    log.info("fetch done, %d game failures", failures)
    return 1 if failures else 0

def cmd_build(args) -> int:
    from fhdb import build
    build.build(Path(args.root), Path(args.db), [args.season] if args.season else None)
    return 0


def cmd_validate(args) -> int:
    from fhdb import validate
    n = validate.run(Path(args.db), Path(args.out), date.today())
    log.info("validation report: %s (%d derivation errors)", args.out, n)
    return 1 if n else 0


def cmd_xg(args) -> int:
    from fhdb import xg
    from fhdb.xg_model import XgError
    try:
        out = xg.run(Path(args.db), Path(args.models), date.today())
    except XgError as e:
        log.error("xg: %s", e)
        return 2
    log.info("xg %s: %d shots scored (completed seasons %s)", out["model_version"], out["shots"], out["completed"])
    return 0


def cmd_xg_report(args) -> int:
    from fhdb import xg_report
    from fhdb.xg_model import XgError
    try:
        xg_report.write_report(Path(args.db), Path(args.out))
    except XgError as e:
        log.error("xg-report: %s", e)
        return 2
    log.info("xg report: %s", args.out)
    return 0


def cmd_study(args) -> int:
    from fhdb import study
    try:
        study.run(Path(args.db), Path(args.out), date.today())
    except study.StudyError as e:
        log.error("study: %s", e)
        return 2
    log.info("study report: %s", args.out)
    return 0


def cmd_project(args) -> int:
    from fhdb import project
    from fhdb.proj_config import ConfigError
    scoring = Path(args.scoring or ("scoring.toml" if Path("scoring.toml").exists() else "scoring.example.toml"))
    overrides = Path(args.overrides) if args.overrides else (Path("overrides.toml") if Path("overrides.toml").exists() else None)
    out = Path(args.out)
    try:
        if args.rescore:
            project.rescore(Path(args.db), scoring, out)
        else:
            as_of = date.fromisoformat(args.as_of) if args.as_of else date.today()
            project.run(Path(args.db), scoring, overrides, args.sims, args.seed, as_of, out)
    except ConfigError as e:
        log.error("project: %s", e)
        return 2
    log.info("projections: %s", out / "projections.md")
    return 0


def cmd_project_backtest(args) -> int:
    from fhdb import proj_backtest
    from fhdb.proj_config import ConfigError
    scoring = Path(args.scoring or ("scoring.toml" if Path("scoring.toml").exists() else "scoring.example.toml"))
    try:
        proj_backtest.backtest(Path(args.db), scoring, args.sims, Path(args.out), date.today())
    except ConfigError as e:
        log.error("project-backtest: %s", e)
        return 2
    log.info("backtest report: %s", Path(args.out) / "projection-backtest.md")
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(prog="fhdb")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    g = f.add_mutually_exclusive_group(required=True)
    g.add_argument("--season", type=int)
    g.add_argument("--since-last", action="store_true")
    g.add_argument("--all", action="store_true")
    f.add_argument("--root", default="data/raw")
    f.set_defaults(func=cmd_fetch)
    b = sub.add_parser("build")
    b.add_argument("--season", type=int)
    b.add_argument("--root", default="data/raw")
    b.add_argument("--db", default="data/fhdb.duckdb")
    b.set_defaults(func=cmd_build)
    v = sub.add_parser("validate")
    v.add_argument("--db", default="data/fhdb.duckdb")
    v.add_argument("--out", default="data/validation.md")
    v.set_defaults(func=cmd_validate)
    x = sub.add_parser("xg")
    x.add_argument("--db", default="data/fhdb.duckdb")
    x.add_argument("--models", default="data/models/xg")
    x.set_defaults(func=cmd_xg)
    r = sub.add_parser("xg-report")
    r.add_argument("--db", default="data/fhdb.duckdb")
    r.add_argument("--out", default="data/xg-report.md")
    r.set_defaults(func=cmd_xg_report)
    st = sub.add_parser("study")
    st.add_argument("--db", default="data/fhdb.duckdb")
    st.add_argument("--out", default="data/study-report.md")
    st.set_defaults(func=cmd_study)
    pj = sub.add_parser("project")
    pj.add_argument("--scoring")
    pj.add_argument("--overrides")
    pj.add_argument("--sims", type=int, default=2000)
    pj.add_argument("--seed", type=int, default=0)
    pj.add_argument("--as-of")
    pj.add_argument("--rescore", action="store_true")
    pj.add_argument("--db", default="data/fhdb.duckdb")
    pj.add_argument("--out", default="data")
    pj.set_defaults(func=cmd_project)
    pb = sub.add_parser("project-backtest")
    pb.add_argument("--scoring")
    pb.add_argument("--sims", type=int, default=500)
    pb.add_argument("--db", default="data/fhdb.duckdb")
    pb.add_argument("--out", default="data")
    pb.set_defaults(func=cmd_project_backtest)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
