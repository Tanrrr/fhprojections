"""Season schedule (including future games) and current rosters."""
from datetime import date

from fhdb.fetch import FINAL_STATE_ID, GAME_TYPES

ROSTER_GROUPS = ("forwards", "defensemen", "goalies")


def parse_schedule(season_games_json: dict, season: int) -> list[dict]:
    return [{"game_id": r["id"], "season": season, "game_type": r["gameType"], "date": date.fromisoformat(r["gameDate"]),
             "home_id": r["homeTeamId"], "away_id": r["visitingTeamId"], "final": r["gameStateId"] == FINAL_STATE_ID}
            for r in season_games_json.get("data", []) if r["gameType"] in GAME_TYPES]


def parse_roster(roster_json: dict, team_id: int) -> list[dict]:
    return [{"player_id": p["id"], "team_id": team_id, "position": p.get("positionCode")}
            for grp in ROSTER_GROUPS for p in roster_json.get(grp) or []]
