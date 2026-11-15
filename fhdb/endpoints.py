"""The only place API URLs live."""
WEB = "https://api-web.nhle.com/v1"
STATS = "https://api.nhle.com/stats/rest/en"


def pbp(game_id: int) -> str:
    return f"{WEB}/gamecenter/{game_id}/play-by-play"


def boxscore(game_id: int) -> str:
    return f"{WEB}/gamecenter/{game_id}/boxscore"


def shifts(game_id: int) -> str:
    return f"{STATS}/shiftcharts?cayenneExp=gameId={game_id}"


def player_landing(player_id: int) -> str:
    return f"{WEB}/player/{player_id}/landing"


def season_games(season: int) -> str:
    return f"{STATS}/game?cayenneExp=season={season}"


def moneypuck_shots(start_year: int) -> str:
    return f"https://peter-tanner.com/moneypuck/downloads/shots_{start_year}.zip"


def teams() -> str:
    return f"{STATS}/team"


def roster(tricode: str) -> str:
    return f"{WEB}/roster/{tricode}/current"
