import gzip
import json
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE_IDS = sorted(int(p.name) for p in FIXTURES.iterdir() if p.is_dir())
MODERN = 2023020007  # has a PP goal and an EN goal
BAD_SHIFTS = 2023020687  # NHL shift chart over-counts some players by ~200 s
GOOD_SHIFTS = [g for g in FIXTURE_IDS if g != BAD_SHIFTS]


def load(game_id: int, kind: str) -> dict:
    with gzip.open(FIXTURES / str(game_id) / f"{kind}.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def shootout_winner_goal(box: dict) -> int:
    return 1 if box.get("gameOutcome", {}).get("lastPeriodType") == "SO" else 0


def goalies(game_id: int) -> set[int]:
    return {r["playerId"] for r in load(game_id, "pbp")["rosterSpots"] if r["positionCode"] == "G"}
