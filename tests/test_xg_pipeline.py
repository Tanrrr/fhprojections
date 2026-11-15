from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pytest

from fhdb.xg import run
from fhdb.xg_model import XgError
from tests.xg_synth import make_shots


def _synthetic_db(tmp_path, seasons=(20212022, 20222023, 20232024, 20262027)):
    shots, games = make_shots(list(seasons), games_per_season=40)
    shots = shots.drop(columns=["home_id", "date"])
    odd = shots.iloc[:8].copy()
    odd["event_id"] = np.arange(1000, 1008)
    odd.loc[odd.index[:3], ["type", "is_goal", "is_block_location"]] = ["blocked-shot", False, True]
    odd.loc[odd.index[3], "strength"] = "1v0"
    odd.loc[odd.index[4], ["type", "is_goal", "shot_type"]] = ["goal", True, None]
    odd.loc[odd.index[5:7], ["x", "y", "distance", "angle"]] = np.nan
    odd.loc[odd.index[7], "strength"] = None
    db = tmp_path / "t.duckdb"
    con = duckdb.connect(str(db))
    con.register("s", pd.concat([shots, odd], ignore_index=True))
    con.register("g", games)
    con.execute("CREATE TABLE shots AS SELECT * FROM s")
    con.execute("CREATE TABLE games AS SELECT * FROM g")
    con.close()
    return db


def test_pipeline_end_to_end(tmp_path):
    db = _synthetic_db(tmp_path)
    out = run(db, tmp_path / "models", date(2026, 11, 14))
    con = duckdb.connect(str(db))
    n_included = con.execute("SELECT count(*) FROM shots WHERE type <> 'blocked-shot' AND strength IS DISTINCT FROM '1v0' "
                             "AND NOT (is_goal AND shot_type IS NULL)").fetchone()[0]
    assert con.execute("SELECT count(*), count(DISTINCT (game_id, event_id)), count(xg) FROM xg_shots").fetchone() == (n_included,) * 3
    assert con.execute("SELECT count(*) FROM goalie_skill WHERE \"window\" = 'pooled'").fetchone()[0] > 0
    assert out["shots"] == n_included


def test_too_few_completed_seasons(tmp_path):
    db = _synthetic_db(tmp_path, seasons=[20232024, 20262027])
    with pytest.raises(XgError, match="need 2 completed seasons, have 1"):
        run(db, tmp_path / "models", date(2026, 11, 14))
