import numpy as np
import pandas as pd
import pytest

from fhdb.proj_inputs import posterior, skater_talent
from tests.proj_synth import as_of_after, make_world


def _args(w, games=20, extra_roster_player=None):
    rosters = w.rosters
    if extra_roster_player:
        rosters = pd.concat([rosters, pd.DataFrame([{"player_id": extra_roster_player, "team_id": 1, "position": "C"}])],
                            ignore_index=True)
    return (w.panels["player"], w.players, w.careers, w.constants, as_of_after(w, games), w.current_season, rosters)


def test_posterior_matches_shrink():
    m, v = posterior(np.array([10.0]), np.array([500.0]), np.array([0.02]), np.array([1e-4]), np.array([0.02]))
    k = 0.02 / 1e-4
    assert m[0] == pytest.approx((10 + k * 0.02) / (500 + k)) and v[0] == pytest.approx(0.02 / (500 + k))


def test_more_games_narrow_talent():
    w = make_world()
    early = skater_talent(*_args(w, games=5)).set_index("player_id")
    late = skater_talent(*_args(w, games=20)).set_index("player_id")
    both = early.index.intersection(late.index)
    assert (late.loc[both, "sog_var"] < early.loc[both, "sog_var"]).mean() > 0.95


def test_unknown_callup_gets_position_prior():
    w = make_world()
    t = skater_talent(*_args(w, extra_roster_player=999999)).set_index("player_id")
    assert "no NHL history" in t.loc[999999, "note"] and np.isfinite(t.loc[999999, "ev_points_mean"])
