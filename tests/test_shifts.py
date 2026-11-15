import pytest

from fhdb.events import parse_events
from fhdb.shifts import on_ice, parse_shifts, toi_split
from tests.helpers import FIXTURE_IDS, GOOD_SHIFTS, goalies, load


def _clock(t):
    m, s = t.split(":")
    return int(m) * 60 + int(s)


def boxscore_skater_toi(box):
    out = {}
    for side in ("homeTeam", "awayTeam"):
        for grp in ("forwards", "defense"):
            for p in box["playerByGameStats"][side][grp]:
                out[p["playerId"]] = _clock(p["toi"])
    return out


@pytest.mark.parametrize("g", GOOD_SHIFTS)
def test_toi_matches_boxscore(g):
    split = toi_split(parse_shifts(load(g, "shifts")), goalies(g))
    for pid, box_toi in boxscore_skater_toi(load(g, "boxscore")).items():
        if box_toi == 0:  # dressed, never played: no shifts
            continue
        assert abs(split[pid]["toi"] - box_toi) <= 3, pid


@pytest.mark.parametrize("g", FIXTURE_IDS)
def test_toi_parts_sum(g):
    for v in toi_split(parse_shifts(load(g, "shifts")), goalies(g)).values():
        assert v["toi_ev"] + v["toi_pp"] + v["toi_sh"] == v["toi"]


@pytest.mark.parametrize("g", FIXTURE_IDS)
def test_goal_scorer_on_ice_for_own_goal(g):
    ev = parse_events(load(g, "pbp"))
    on = {(r["event_id"], r["player_id"]) for r in on_ice(parse_shifts(load(g, "shifts")), ev, goalies(g))}
    for e in (e for e in ev if e["type"] == "goal" and not e["is_shootout"]):
        assert (e["event_id"], e["scorer_id"]) in on


@pytest.mark.parametrize("g", FIXTURE_IDS)
def test_faceoff_takers_on_ice(g):
    ev = parse_events(load(g, "pbp"))
    on = {(r["event_id"], r["player_id"]) for r in on_ice(parse_shifts(load(g, "shifts")), ev, goalies(g))}
    fos = [e for e in ev if e["type"] == "faceoff" and e["fo_winner_id"]]
    hits = sum((e["event_id"], e["fo_winner_id"]) in on and (e["event_id"], e["fo_loser_id"]) in on for e in fos)
    assert hits >= 0.98 * len(fos)


@pytest.mark.parametrize("g", GOOD_SHIFTS)
def test_skater_counts_match_situation(g):
    pbp = load(g, "pbp")
    home = pbp["homeTeam"]["id"]
    ev = [e for e in parse_events(pbp) if not e["is_shootout"] and e["home_skaters"] is not None]
    rows = on_ice(parse_shifts(load(g, "shifts")), ev, goalies(g))
    counts = {}
    for r in rows:
        if not r["is_goalie"]:
            key = (r["event_id"], r["team_id"] == home)
            counts[key] = counts.get(key, 0) + 1
    ok = sum(counts.get((e["event_id"], True), 0) == e["home_skaters"]
             and counts.get((e["event_id"], False), 0) == e["away_skaters"] for e in ev)
    assert ok >= 0.95 * len(ev)


def test_empty_shifts_is_missing():
    assert parse_shifts({"data": []}) == [] and toi_split([], set()) == {}


def test_shifts_usable_detects_missing_goalie():
    from fhdb.shifts import shifts_usable
    from tests.helpers import MODERN
    sh, gids = parse_shifts(load(MODERN, "shifts")), goalies(MODERN)
    assert shifts_usable(sh, gids)
    home_goalie = next(s["player_id"] for s in sh if s["player_id"] in gids)
    assert not shifts_usable([s for s in sh if s["player_id"] != home_goalie], gids)
