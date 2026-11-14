from statistics import median

import pytest

from fhdb.events import parse_events
from fhdb.shots import build_shots
from tests.helpers import FIXTURE_IDS, MODERN, load


def _inputs(g):
    pbp = load(g, "pbp")
    roster = {r["playerId"]: r["teamId"] for r in pbp["rosterSpots"]}
    return parse_events(pbp), roster, pbp["homeTeam"]["id"]


@pytest.mark.parametrize("g", FIXTURE_IDS)
def test_shooter_team_from_roster_for_blocks(g):
    ev, roster, home = _inputs(g)
    rows = [r for r in build_shots(ev, roster, {}, home) if r["type"] == "blocked-shot"]
    assert rows and all(r["shooter_team_id"] == roster[r["shooter_id"]] for r in rows)


def _one(x, y, hand="L"):
    ev = [{"game_id": 1, "event_id": 1, "sort_order": 1, "period": 1, "is_shootout": False, "game_seconds": 30,
           "type": "shot-on-goal", "event_team_id": 10, "x": x, "y": y, "home_skaters": 5, "away_skaters": 5,
           "home_goalie_in": True, "away_goalie_in": True, "home_score_before": 0, "away_score_before": 0,
           "shooter_id": 7, "goalie_id": 9, "shot_type": "wrist", "reason": None}]
    return build_shots(ev, {7: 10}, {7: {"shoots": hand}}, 10)[0]


def test_geometry():
    r = _one(89 - 10, 10)
    assert r["distance"] == pytest.approx(14.142, abs=0.01) and r["angle"] == pytest.approx(45.0, abs=0.01)


def test_off_wing():
    assert _one(60, -10, "L")["off_wing"] and not _one(60, 10, "L")["off_wing"] and _one(60, 10, "R")["off_wing"]


@pytest.mark.parametrize("g", FIXTURE_IDS)
def test_goals_have_reasonable_distance(g):
    ev, roster, home = _inputs(g)
    assert median(r["distance"] for r in build_shots(ev, roster, {}, home) if r["is_goal"]) < 30


def test_empty_net_and_prev_context():
    ev, roster, home = _inputs(MODERN)
    rows = build_shots(ev, roster, {}, home)
    assert any(r["empty_net"] and r["is_goal"] for r in rows)
    with_prev = [r for r in rows if r["prev_type"] is not None]
    assert len(with_prev) >= 0.95 * len(rows) and all(r["prev_dt"] >= 0 for r in with_prev)


def test_shootout_excluded():
    ev, roster, home = _inputs(MODERN)
    so = [{**ev[0], "is_shootout": True, "type": "goal"}]
    assert build_shots(so, roster, {}, home) == []
