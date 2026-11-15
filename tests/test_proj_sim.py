from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from fhdb.proj_config import Override
from fhdb.proj_sim import simulate
from tests.proj_synth import fixed_inputs, two_team_goalie_inputs


def test_expected_goals_match_rate_times_minutes():
    inp = fixed_inputs(n_games=40, toi=18.0, ev_points_rate=0.04, goal_share=0.4, talent_var=1e-12, env_var=0.0)
    out = simulate(inp, n_sims=4000)
    assert out["G"][0].mean() == pytest.approx(0.04 * 18 * 0.8 * 40 * 0.4, rel=0.05)  # toi_ev = 0.8 * toi


def test_more_talent_uncertainty_wider_range():
    narrow = simulate(fixed_inputs(talent_var=1e-12), 3000)["PTS"][0]
    wide = simulate(fixed_inputs(talent_var=4e-4), 3000)["PTS"][0]
    assert np.percentile(wide, 90) - np.percentile(wide, 10) > np.percentile(narrow, 90) - np.percentile(narrow, 10)


def test_same_seed_same_output_and_override_isolated():
    inp = fixed_inputs(n_players=3)
    a, b = simulate(inp, 500, seed=7), simulate(inp, 500, seed=7)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    c = simulate(replace(inp, overrides=[Override(int(inp.skaters.player_id[0]), date(2099, 1, 1), None, False)]), 500, seed=7)
    assert c["GP"][0].max() == 0 and np.array_equal(a["G"][1], c["G"][1])


def test_out_until_zeroes_games():
    inp = fixed_inputs()
    until = inp.games.date.max() + timedelta(days=1)
    c = simulate(replace(inp, overrides=[Override(int(inp.skaters.player_id[0]), until, None, False)]), 200)
    assert c["GP"][0].max() == 0


def test_goalie_wins_follow_team_strength():
    out = simulate(two_team_goalie_inputs(strong_gf=4.0, weak_gf=2.0), 2000)
    assert out["W"][0].mean() > out["W"][1].mean()


def test_currently_out_player_misses_rest_of_spell():
    inp = fixed_inputs(n_games=40)
    inp.skaters["out_now"] = 8
    out = simulate(replace(inp, spell_lengths=np.array([10])), 300)
    assert (out["GP"][0] == 38).all()                             # spell of 10, 8 already missed -> 2 more


def test_starter_can_lose_the_job():
    import pandas as pd
    inp = two_team_goalie_inputs(n_games=60)
    g = pd.DataFrame({"player_id": [50, 51, 60], "team_id": [1, 1, 2], "start_share": [0.8, 0.2, 1.0],
                      "sv_mean": 0.9, "sv_var": 1e-6, "reported": True})
    keep = simulate(replace(inp, goalies=g, goalie_swap_p=0.0), 1000)["GS"]
    swap = simulate(replace(inp, goalies=g, goalie_swap_p=1.0), 1000)["GS"]
    assert swap[0].mean() < keep[0].mean() - 5 and swap[1].mean() > keep[1].mean() + 5


def test_one_missed_game_is_not_an_absence():
    inp = fixed_inputs(n_games=40)
    inp.skaters["out_now"] = 1
    out = simulate(replace(inp, spell_lengths=np.array([10, 50])), 300)
    assert (out["GP"][0] == 40).all()


def test_every_game_has_exactly_one_winner():
    n_games, n_sims = 60, 500
    out = simulate(two_team_goalie_inputs(strong_gf=3.0, weak_gf=3.0, n_games=n_games), n_sims)
    assert out["W"].sum() == n_games * n_sims
    assert out["L"].sum() + out["OTL"].sum() == n_games * n_sims
    assert np.array_equal(out["W"] + out["L"] + out["OTL"], out["GS"])
