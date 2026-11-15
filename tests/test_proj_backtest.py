from datetime import date

import pandas as pd

from fhdb import proj_inputs
from fhdb.proj_backtest import truncate
from tests.proj_synth import backtest_world, make_world


def test_truncate_hides_the_future():
    w = make_world()
    t = truncate(w.panels, w.completed[-1], date(2023, 12, 1))
    for p in t.values():
        assert (p.season <= w.completed[-1]).all()
        last = p[p.season == w.completed[-1]]
        assert last.empty or (pd.to_datetime(last.date) < pd.Timestamp("2023-12-01")).all()


def test_backtest_fits_constants_without_target_season(monkeypatch):
    seen = []
    real = proj_inputs.constants_from_fit
    monkeypatch.setattr(proj_inputs, "constants_from_fit", lambda p, pl, c, s: seen.append(s) or real(p, pl, c, s))
    per, summary = backtest_world(make_world(), n_sims=50)
    assert seen and all(t not in s for t, s in zip(per.season.unique(), seen))
    assert {"coverage_10_90", "mae_model", "mae_pace"} <= set(summary.columns)


def test_actual_points_zero_for_projected_player_who_never_played_again():
    from fhdb.proj_backtest import _actual_fp
    from tests.proj_synth import example_scoring
    proj = pd.DataFrame({"player_id": [1, 2, 50], "kind": ["skater", "skater", "goalie"]})
    act = pd.DataFrame({"G": [2.0], "W": [0.0]}, index=pd.Index([1], name="player_id"))
    out = _actual_fp(proj, act, example_scoring())
    assert out == [6.0, 0.0, 0.0]
