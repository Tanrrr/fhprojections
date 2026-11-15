"""Season game lists and fetching raw game data into the versioned cache."""
import logging
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from fhdb import cache, endpoints, http

log = logging.getLogger(__name__)

GAME_TYPES = (2, 3)  # regular season, playoffs
FINAL_STATE_ID = 7
REFETCH_DAYS = 14
FIRST_SEASON = 20102011


@dataclass(frozen=True)
class GameRef:
    game_id: int
    season: int
    game_type: int
    date: date
    final: bool


def game_rel(season: int, game_id: int, kind: str) -> str:
    return f"{season}/{game_id}/{kind}"


def player_rel(player_id: int) -> str:
    return f"players/{player_id}/landing"


def schedule_rel(season: int) -> str:
    return f"schedule/{season}"  # outside the season folder: build treats every entry there as a game


def fetch_schedule(season: int, root: Path, fetched_at: str) -> list[GameRef]:
    """Season game list (future games included), cached for the projections' schedule table."""
    raw = http.get_json(endpoints.season_games(season))
    cache.write_version(root, schedule_rel(season), raw, fetched_at)
    return _refs(raw["data"], season)


def fetch_rosters(root: Path, season: int, fetched_at: str) -> None:
    """Current roster of every team in this season's schedule (32 requests)."""
    sched = cache.read_latest(root, schedule_rel(season)) or {"data": []}
    team_ids = {r[k] for r in sched["data"] for k in ("homeTeamId", "visitingTeamId")}
    codes = {t["id"]: t["triCode"] for t in http.get_json(endpoints.teams())["data"]}
    for tid in sorted(team_ids):
        if tid in codes:
            cache.write_version(root, f"rosters/{tid}", http.get_json(endpoints.roster(codes[tid])), fetched_at)


def list_season_games(season: int) -> list[GameRef]:
    return _refs(http.get_json(endpoints.season_games(season))["data"], season)


def _refs(rows: list[dict], season: int) -> list[GameRef]:
    return sorted(
        (
            GameRef(r["id"], season, r["gameType"], date.fromisoformat(r["gameDate"]), r["gameStateId"] == FINAL_STATE_ID)
            for r in rows
            if r["gameType"] in GAME_TYPES
        ),
        key=lambda g: g.game_id,
    )


def _shifts_missing(root: Path, g: GameRef) -> bool:
    s = cache.read_latest(root, game_rel(g.season, g.game_id, "shifts"))
    return not (s and s.get("data"))


def games_to_fetch(refs: list[GameRef], root: Path, today: date, current_season: int) -> list[GameRef]:
    cutoff = today - timedelta(days=REFETCH_DAYS)
    out = []
    for g in refs:
        if not g.final:
            continue
        cached = all(cache.has(root, game_rel(g.season, g.game_id, k)) for k in ("pbp", "shifts", "boxscore"))
        if not cached or g.date >= cutoff or (g.season == current_season and _shifts_missing(root, g)):
            out.append(g)
    return out


def fetch_game(ref: GameRef, root: Path, fetched_at: str) -> None:
    for kind, url in (
        ("pbp", endpoints.pbp(ref.game_id)),
        ("shifts", endpoints.shifts(ref.game_id)),
        ("boxscore", endpoints.boxscore(ref.game_id)),
    ):
        cache.write_version(root, game_rel(ref.season, ref.game_id, kind), http.get_json(url), fetched_at)


def roster_ids(root: Path, ref: GameRef) -> set[int]:
    pbp = cache.read_latest(root, game_rel(ref.season, ref.game_id, "pbp")) or {}
    return {r["playerId"] for r in pbp.get("rosterSpots", [])}


def fetch_players(player_ids: set[int], root: Path, fetched_at: str, refresh: set[int] = frozenset()) -> None:
    """Fetch landing pages for uncached ids, plus ids in `refresh` (current-season players)."""
    for pid in sorted(player_ids):
        if pid in refresh or not cache.has(root, player_rel(pid)):
            try:
                cache.write_version(root, player_rel(pid), http.get_json(endpoints.player_landing(pid)), fetched_at)
            except RuntimeError as e:
                log.error("player %s landing failed: %s", pid, e)
