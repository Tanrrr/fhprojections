"""Raw cache -> DuckDB. No network access: this module must never import fhdb.http."""
import gzip
import json
import logging
import re
from pathlib import Path

import duckdb
import pandas as pd

from fhdb import cache, moneypuck
from fhdb.events import parse_events
from fhdb.games import game_info, goalie_games, player_games
from fhdb.players import career_rows, official_season_totals, parse_player
from fhdb.schedule import parse_roster, parse_schedule
from fhdb.shifts import on_ice, parse_shifts, shared_5v5_seconds, shifts_usable, toi_split
from fhdb.shots import build_shots

log = logging.getLogger(__name__)

SEASON_TABLES = ("games", "events", "shifts", "event_on_ice", "player_games", "goalie_games", "shots")

SHOT_COMPARE_SQL = """
CREATE OR REPLACE VIEW shot_compare AS
WITH cand AS (
    SELECT s.game_id, s.event_id, m.shotID AS mp_shot_id, m.season AS mp_season,
           m.xGoal AS mp_xg, m.xCordAdjusted AS mp_x, m.yCordAdjusted AS mp_y, m.shotType AS mp_shot_type,
           abs(m.time - s.game_seconds) AS dt
    FROM shots s
    JOIN moneypuck_shots m
      ON m.nhl_game_id = s.game_id AND m.period = s.period
     AND CAST(m.shooterPlayerId AS BIGINT) = s.shooter_id
     AND abs(m.time - s.game_seconds) <= 2
     AND m.event = CASE s.type WHEN 'goal' THEN 'GOAL' WHEN 'shot-on-goal' THEN 'SHOT' ELSE 'MISS' END
    WHERE s.type <> 'blocked-shot'
), ranked AS (
    SELECT *, row_number() OVER (PARTITION BY game_id, event_id ORDER BY dt, mp_shot_id) AS r_ours,
              row_number() OVER (PARTITION BY game_id, mp_shot_id ORDER BY dt, event_id) AS r_mp  -- shotID restarts in playoffs
    FROM cand
)
SELECT s.*, r.mp_xg, r.mp_x, r.mp_y, r.mp_shot_type, r.mp_shot_id, r.mp_season, r.mp_shot_id IS NOT NULL AS matched
FROM shots s
LEFT JOIN (SELECT * FROM ranked WHERE r_ours = 1 AND r_mp = 1) r USING (game_id, event_id)
WHERE s.type <> 'blocked-shot'
"""


def _seasons(root: Path) -> list[int]:
    return sorted(int(p.name) for p in Path(root).iterdir() if re.fullmatch(r"\d{8}", p.name))


def _latest_json(path_glob: list[Path]) -> dict | None:
    if not path_glob:
        return None
    with gzip.open(sorted(path_glob)[-1], "rt", encoding="utf-8") as f:
        return json.load(f)


def load_players(root: Path) -> tuple[list[dict], list[dict], list[dict]]:
    players, totals, careers = [], [], []
    pdir = Path(root) / "players"
    if not pdir.exists():
        return players, totals, careers
    for d in pdir.iterdir():
        landing = _latest_json(list(d.glob("landing.*.json.gz")))
        if landing:
            players.append(parse_player(landing))
            totals.extend(official_season_totals(landing))
            careers.extend(career_rows(landing))
    return players, totals, careers


def build_game(season: int, game_dir: Path, players: dict[int, dict]) -> dict[str, list[dict]]:
    rel = f"{season}/{game_dir.name}"
    pbp = cache.read_latest(game_dir.parent.parent, f"{rel}/pbp")
    box = cache.read_latest(game_dir.parent.parent, f"{rel}/boxscore")
    shifts_json = cache.read_latest(game_dir.parent.parent, f"{rel}/shifts")
    if pbp is None or box is None:
        raise ValueError("missing pbp or boxscore")
    game = game_info(box)
    sh = parse_shifts(shifts_json)
    goalie_ids = {r["playerId"] for r in pbp.get("rosterSpots", []) if r.get("positionCode") == "G"}
    usable = bool(sh) and shifts_usable(sh, goalie_ids)
    game["shifts_missing"] = not sh
    game["shifts_unusable"] = not usable
    roster = {r["playerId"]: r["teamId"] for r in pbp.get("rosterSpots", [])}
    ev = parse_events(pbp)
    tag = {"season": season, "game_type": game["game_type"]}
    shots = [{**r, **tag} for r in build_shots(ev, roster, players, game["home_id"])]
    return {
        "games": [game],
        "events": [{**r, **tag} for r in ev],
        "shifts": [{**r, **tag} for r in sh],
        "event_on_ice": [{**r, **tag} for r in on_ice(sh, ev, goalie_ids)],
        "player_games": player_games(game, box, ev, toi_split(sh, goalie_ids) if usable else {},
                                     shared_5v5_seconds(sh, goalie_ids) if usable else {}),
        "goalie_games": goalie_games(game, box),
        "shots": shots,
    }


WIDEN = {("NULL", None), ("INTEGER", "DOUBLE"), ("BIGINT", "DOUBLE"), ("INTEGER", "BIGINT")}


def _evolve_schema(con, table: str) -> None:
    """Add new columns and widen columns typed by an earlier season (all-NULL -> real type, int -> double)."""
    have = {r[0]: r[1].strip('"') for r in con.execute(f"DESCRIBE {table}").fetchall()}
    for col, typ, *_ in con.execute("DESCRIBE SELECT * FROM df").fetchall():
        typ = typ.strip('"')
        if typ == "NULL":
            continue
        if col not in have:
            con.execute(f'ALTER TABLE {table} ADD COLUMN "{col}" {typ}')
        elif (have[col], None) in WIDEN or (have[col], typ) in WIDEN:
            con.execute(f'ALTER TABLE {table} ALTER COLUMN "{col}" SET DATA TYPE {typ}')


def _replace(con, table: str, df: pd.DataFrame, where: str) -> None:
    if df.empty:
        return
    con.register("df", df)
    con.execute(f"CREATE TABLE IF NOT EXISTS {table} AS SELECT * FROM df WHERE false")
    _evolve_schema(con, table)
    con.execute(f"DELETE FROM {table} WHERE {where}")
    con.execute(f"INSERT INTO {table} BY NAME SELECT * FROM df")
    con.unregister("df")


def build_season(con, root: Path, season: int, players: dict[int, dict]) -> None:
    rows: dict[str, list[dict]] = {t: [] for t in SEASON_TABLES}
    errors = []
    for game_dir in sorted((Path(root) / str(season)).iterdir()):
        try:
            for t, r in build_game(season, game_dir, players).items():
                rows[t].extend(r)
        except Exception as e:  # one bad game must not stop the season; it is recorded, not hidden
            log.error("game %s failed: %s", game_dir.name, e)
            errors.append({"game_id": int(game_dir.name), "season": season, "stage": "parse", "error": repr(e)})
    for t in SEASON_TABLES:
        _replace(con, t, pd.DataFrame(rows[t]), f"season = {season}")
    con.execute("CREATE TABLE IF NOT EXISTS build_errors (game_id BIGINT, season INTEGER, stage VARCHAR, error VARCHAR)")
    con.execute(f"DELETE FROM build_errors WHERE season = {season}")
    if errors:
        _replace(con, "build_errors", pd.DataFrame(errors), "false")
    mp = moneypuck.latest_path(root, season // 10000)
    if mp:
        try:
            _replace(con, "moneypuck_shots", moneypuck.load_season(mp), f"season = {season // 10000}")
        except Exception as e:  # comparison data must not block our own tables
            log.error("moneypuck %s failed: %s", season, e)
            _replace(con, "build_errors", pd.DataFrame([{"game_id": 0, "season": season, "stage": "moneypuck",
                                                         "error": repr(e)}]), "false")
    log.info("season %s: %d games, %d errors", season, len(rows["games"]), len(errors))


def _write_schedule_and_rosters(con, root: Path) -> None:
    """schedule: cached season game lists; seasons without one (fetched before caching existed) come from games.
    rosters: latest cached version per team, with its fetch time as as_of."""
    rows = []
    for f in sorted((Path(root) / "schedule").glob("*.json.gz")):
        season = int(f.name.split(".")[0])
        if season not in {r["season"] for r in rows}:
            rows += parse_schedule(cache.read_latest(root, f"schedule/{season}") or {}, season)
    sched = pd.DataFrame(rows, columns=["game_id", "season", "game_type", "date", "home_id", "away_id", "final"])
    tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    if "games" in tables:
        played = con.execute("SELECT game_id, season, game_type, date, home_id, away_id, true AS final FROM games").df()
        played = played[~played.season.isin(sched.season)]
        sched = pd.concat([sched, played], ignore_index=True) if len(sched) else played
    con.register("df", sched)
    con.execute("CREATE OR REPLACE TABLE schedule AS SELECT * FROM df")
    con.unregister("df")
    ros = []
    for d in sorted((Path(root) / "rosters").glob("*.json.gz")):
        tid = int(d.name.split(".")[0])
        if tid in {r["team_id"] for r in ros}:
            continue
        stamp = sorted((Path(root) / "rosters").glob(f"{tid}.*.json.gz"))[-1].name.split(".")[1]
        ros += [{**r, "as_of": stamp} for r in parse_roster(cache.read_latest(root, f"rosters/{tid}") or {}, tid)]
    if ros:
        con.register("df", pd.DataFrame(ros))
        con.execute("CREATE OR REPLACE TABLE rosters AS SELECT * FROM df")
        con.unregister("df")


def build(root: Path, db_path: Path, seasons: list[int] | None = None) -> None:
    root, db_path = Path(root), Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    players, totals, careers = load_players(root)
    by_id = {p["player_id"]: p for p in players}
    with duckdb.connect(str(db_path)) as con:
        for t, data in (("players", players), ("official_totals", totals), ("career_seasons", careers)):
            if data:
                con.execute(f"DROP TABLE IF EXISTS {t}")
                con.register("df", pd.DataFrame(data))
                con.execute(f"CREATE TABLE {t} AS SELECT * FROM df")
                con.unregister("df")
        for season in seasons or _seasons(root):
            build_season(con, root, season, by_id)
        _write_schedule_and_rosters(con, root)
        tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
        if {"shots", "moneypuck_shots"} <= tables:
            con.execute(SHOT_COMPARE_SQL)
