import pytest

from fhdb.events import parse_events
from fhdb.games import game_info, goalie_games, player_games
from fhdb.shifts import on_ice, parse_shifts, shared_5v5_seconds, toi_split
from tests.helpers import FIXTURE_IDS, goalies, load


def _rows(g):
    pbp, box = load(g, "pbp"), load(g, "boxscore")
    sh = parse_shifts(load(g, "shifts"))
    ev = parse_events(pbp)
    gids = goalies(g)
    return player_games(game_info(box), box, ev, toi_split(sh, gids), shared_5v5_seconds(sh, gids)), box


@pytest.mark.parametrize("g", FIXTURE_IDS)
def test_player_games_match_boxscore(g):
    rows, box = _rows(g)
    by = {r["player_id"]: r for r in rows}
    for side in ("homeTeam", "awayTeam"):
        for grp in ("forwards", "defense"):
            for p in box["playerByGameStats"][side][grp]:
                r = by[p["playerId"]]
                assert (r["goals"], r["a1"] + r["a2"], r["sog"], r["ppg"], r["hits"], r["blocks"]) == (
                    p["goals"], p["assists"], p["sog"], p["powerPlayGoals"], p["hits"], p["blockedShots"]), p["playerId"]


@pytest.mark.parametrize("g", FIXTURE_IDS)
def test_linemates_are_teammates(g):
    rows, _ = _rows(g)
    team = {r["player_id"]: r["team_id"] for r in rows}
    for r in rows:
        for m in (r["linemate1_id"], r["linemate2_id"]):
            assert m is None or team[m] == r["team_id"]
    assert sum(r["linemate1_id"] is not None for r in rows) >= 30


def test_missing_shifts_flags_rows():
    box = load(FIXTURE_IDS[0], "boxscore")
    rows = player_games(game_info(box), box, parse_events(load(FIXTURE_IDS[0], "pbp")), {}, {})
    assert rows and all(r["shifts_missing"] and r["toi_pp"] is None and r["toi"] > 0 for r in rows)


@pytest.mark.parametrize("g", FIXTURE_IDS)
def test_goalie_games(g):
    box = load(g, "boxscore")
    gg = goalie_games(game_info(box), box)
    total_ga = sum(r["goals_against"] for r in gg)
    so = 1 if box.get("gameOutcome", {}).get("lastPeriodType") == "SO" else 0
    home = box["homeTeam"]["id"]
    empty_net = sum(1 for e in parse_events(load(g, "pbp")) if e["type"] == "goal" and not e["is_shootout"]
                    and not (e["away_goalie_in"] if e["event_team_id"] == home else e["home_goalie_in"]))
    assert total_ga + empty_net == box["homeTeam"]["score"] + box["awayTeam"]["score"] - so
    assert all(r["saves"] <= r["shots_against"] for r in gg)


@pytest.mark.parametrize("g", FIXTURE_IDS)
def test_toi_is_official_and_splits_add_up(g):
    rows, box = _rows(g)
    by = {r["player_id"]: r for r in rows}
    for side in ("homeTeam", "awayTeam"):
        for grp in ("forwards", "defense"):
            for p in box["playerByGameStats"][side][grp]:
                r = by[p["playerId"]]
                m, s = p["toi"].split(":")
                assert r["toi"] == int(m) * 60 + int(s), p["playerId"]
                assert r["toi_ev"] + r["toi_pp"] + r["toi_sh"] == r["toi"], p["playerId"]
