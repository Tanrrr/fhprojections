from datetime import date

from fhdb.schedule import parse_roster, parse_schedule


def test_parse_schedule_keeps_future_games():
    rows = parse_schedule({"data": [
        {"id": 2026021344, "gameType": 2, "gameDate": "2027-04-10", "homeTeamId": 54, "visitingTeamId": 26, "gameStateId": 1},
        {"id": 2026010001, "gameType": 1, "gameDate": "2026-09-20", "homeTeamId": 1, "visitingTeamId": 2, "gameStateId": 7}]},
        20262027)
    assert rows == [{"game_id": 2026021344, "season": 20262027, "game_type": 2, "date": date(2027, 4, 10),
                     "home_id": 54, "away_id": 26, "final": False}]


def test_parse_roster_all_positions():
    rows = parse_roster({"forwards": [{"id": 1, "positionCode": "C"}], "defensemen": [{"id": 2, "positionCode": "D"}],
                         "goalies": [{"id": 3, "positionCode": "G"}]}, 10)
    assert {(r["player_id"], r["position"]) for r in rows} == {(1, "C"), (2, "D"), (3, "G")}
    assert {r["team_id"] for r in rows} == {10}
