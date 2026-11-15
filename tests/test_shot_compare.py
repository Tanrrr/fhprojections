import duckdb
import pandas as pd

from fhdb.build import SHOT_COMPARE_SQL


def test_playoff_and_regular_shots_sharing_a_moneypuck_id_both_match():
    """MoneyPuck restarts shotID for the playoffs, so (season, shotID) is not unique."""
    con = duckdb.connect()
    shots = pd.DataFrame({"game_id": [2023020001, 2023030111], "event_id": [5, 5], "period": [1, 1],
                          "game_seconds": [100, 100], "shooter_id": [8, 8], "type": ["shot-on-goal"] * 2})
    mp = pd.DataFrame({"nhl_game_id": [2023020001, 2023030111], "shotID": [0, 0], "season": [2023, 2023],
                       "xGoal": [0.1, 0.2], "xCordAdjusted": [60, 60], "yCordAdjusted": [0, 0], "shotType": ["WRIST"] * 2,
                       "time": [100, 100], "period": [1, 1], "shooterPlayerId": [8.0, 8.0], "event": ["SHOT"] * 2})
    con.register("s", shots)
    con.register("m", mp)
    con.execute("CREATE TABLE shots AS SELECT * FROM s")
    con.execute("CREATE TABLE moneypuck_shots AS SELECT * FROM m")
    con.execute(SHOT_COMPARE_SQL)
    assert con.execute("SELECT count(*) FILTER (WHERE matched), count(*) FROM shot_compare").fetchone() == (2, 2)
