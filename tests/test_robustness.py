import duckdb
import pandas as pd

from fhdb import moneypuck
from fhdb.build import _replace


def test_bad_moneypuck_download_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(moneypuck.http, "get_bytes", lambda url: b"<html>error</html>")
    try:
        moneypuck.fetch_season(2023, tmp_path, "20261101T000000")
    except Exception:
        pass
    assert moneypuck.latest_path(tmp_path, 2023) is None


def test_replace_survives_all_null_first_season_and_keeps_floats(tmp_path):
    con = duckdb.connect(str(tmp_path / "t.duckdb"))
    _replace(con, "t", pd.DataFrame({"season": [1], "hand": [None], "v": [3]}), "season = 1")
    _replace(con, "t", pd.DataFrame({"season": [2], "hand": ["L"], "v": [3.7]}), "season = 2")
    assert con.execute("SELECT hand, v FROM t WHERE season = 2").fetchone() == ("L", 3.7)
