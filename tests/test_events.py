import pytest

from fhdb.events import parse_events, parse_situation, strength_for
from tests.helpers import FIXTURE_IDS, load, shootout_winner_goal


def test_situation_parse():
    assert parse_situation("1551") == {"away_goalie": 1, "away_skaters": 5, "home_skaters": 5, "home_goalie": 1}


def test_pulled_goalie_is_not_pp():
    label, pp, sh = strength_for(False, parse_situation("0651"))
    assert label == "6v5" and not pp and not sh


def test_real_pp():
    assert strength_for(True, parse_situation("1451"))[1:] == (True, False)


def test_real_pk_for_away():
    assert strength_for(False, parse_situation("1451"))[1:] == (False, True)


@pytest.mark.parametrize("game_id", FIXTURE_IDS)
def test_goal_count_matches_boxscore(game_id):
    ev = parse_events(load(game_id, "pbp"))
    box = load(game_id, "boxscore")
    goals = [e for e in ev if e["type"] == "goal" and not e["is_shootout"]]
    assert len(goals) == box["homeTeam"]["score"] + box["awayTeam"]["score"] - shootout_winner_goal(box)


@pytest.mark.parametrize("game_id", FIXTURE_IDS)
def test_goals_normalized_toward_positive_x(game_id):
    ev = parse_events(load(game_id, "pbp"))
    goals = [e for e in ev if e["type"] == "goal" and e["x"] is not None and not e["is_shootout"]
             and e["home_goalie_in"] and e["away_goalie_in"]]  # empty-netters can come from anywhere
    assert goals and sum(g["x"] > 0 for g in goals) >= 0.9 * len(goals)


@pytest.mark.parametrize("game_id", FIXTURE_IDS)
def test_score_before_last_goal_is_one_short(game_id):
    ev = parse_events(load(game_id, "pbp"))
    goals = [e for e in ev if e["type"] == "goal" and not e["is_shootout"]]
    last = goals[-1]
    assert last["home_score_before"] + last["away_score_before"] == len(goals) - 1


def test_inferred_direction_matches_defending_side_field():
    from tests.helpers import MODERN
    pbp = load(MODERN, "pbp")
    truth = {e["event_id"]: e["x"] for e in parse_events(pbp)}
    stripped = {**pbp, "plays": [{k: v for k, v in p.items() if k != "homeTeamDefendingSide"} for p in pbp["plays"]]}
    shots = [e for e in parse_events(stripped) if e["type"] in ("goal", "shot-on-goal", "missed-shot") and e["x"] is not None]
    assert sum(e["x"] == truth[e["event_id"]] for e in shots) == len(shots)


def test_takeaway_and_giveaway_carry_the_player():
    ev = parse_events(load(2023020007, "pbp"))
    tg = [e for e in ev if e["type"] in ("takeaway", "giveaway")]
    assert tg and all(e["actor_id"] for e in tg)
