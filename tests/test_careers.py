from fhdb.players import career_rows

LANDING = {"playerId": 8470000, "seasonTotals": [
    {"season": 20152016, "gameTypeId": 2, "leagueAbbrev": "OHL", "teamName": {"default": "London"},
     "gamesPlayed": 60, "goals": 30, "assists": 40, "points": 70},
    {"season": 20152016, "gameTypeId": 3, "leagueAbbrev": "OHL", "teamName": {"default": "London"},
     "gamesPlayed": 18, "goals": 9, "assists": 12, "points": 21},
    {"season": 20162017, "gameTypeId": 2, "leagueAbbrev": "WJC-A", "teamName": {"default": "Canada"},
     "gamesPlayed": 7, "goals": 3, "assists": 2},
    {"season": 20172018, "gameTypeId": 2, "leagueAbbrev": "NHL", "teamName": {"default": "Toronto"},
     "gamesPlayed": 70, "goals": 20, "assists": 25, "points": 45},
]}


def test_career_rows_all_leagues_regular_season_only():
    rows = career_rows(LANDING)
    assert {r["league"] for r in rows} == {"OHL", "NHL", "WJC-A"}
    ohl = next(r for r in rows if r["league"] == "OHL")
    assert (ohl["season"], ohl["gp"], ohl["goals"], ohl["assists"], ohl["points"], ohl["team"]) == (20152016, 60, 30, 40, 70, "London")
    assert next(r for r in rows if r["league"] == "WJC-A")["points"] is None
