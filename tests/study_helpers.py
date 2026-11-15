"""Build a small real DuckDB from fixture games, for study tests."""
from pathlib import Path

import duckdb

from fhdb import build, cache
from tests.helpers import load

STAMP = "20260101T000000"


def fixture_db(tmp_path: Path, game_ids: list[int]) -> Path:
    root, db = Path(tmp_path) / "raw", Path(tmp_path) / "fhdb.duckdb"
    (root / "players").mkdir(parents=True, exist_ok=True)
    for gid in game_ids:
        start = gid // 1_000_000
        season = start * 10000 + start + 1
        for kind in ("pbp", "boxscore", "shifts"):
            cache.write_version(root, f"{season}/{gid}/{kind}", load(gid, kind), STAMP)
    build.build(root, db)
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE xg_shots AS SELECT game_id, event_id, season, 0.1 AS xg, 0.1 AS xg_cal, "
                    "0.1 AS xg_flurry FROM shots WHERE type <> 'blocked-shot'")
    return db
