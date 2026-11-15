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


def test_pace_baseline_is_per_team_game():
    from fhdb.proj_backtest import _baselines
    from tests.proj_synth import example_scoring
    d = [pd.Timestamp("2023-10-10") + pd.Timedelta(days=i) for i in range(20)]
    team = pd.DataFrame({"game_id": range(20), "season": 20232024, "date": d, "team_id": 1})
    goalie = pd.DataFrame({"game_id": range(0, 20, 2), "season": 20232024, "date": d[::2], "player_id": 50, "team_id": 1,
                           "started": True, "win": 1, "saves": 0, "shots_against": 0, "ga": 0, "shutout": 0})
    player = pd.DataFrame(columns=["game_id", "season", "date", "player_id", "team_id"])
    b = _baselines({"player": player, "goalie": goalie, "team": team}, 20232024, date(2023, 11, 30), example_scoring())
    assert b.loc[50, "pace_pg"] == 2.0          # 10 wins x 4 pts over 20 TEAM games, not 10 starts


def test_multiplier_applied_only_when_it_helps():
    from fhdb.proj_backtest import fit_var_multiplier
    def per(cov):   # 100 rows, `cov` share inside the band, two seasons
        inside = [True] * int(100 * cov) + [False] * (100 - int(100 * cov))
        return pd.DataFrame({"position_group": "F", "season": [1, 2] * 50, "fp_p10": 0.0, "fp_p90": 1.0,
                             "actual": [0.5 if i else 5.0 for i in inside]})
    worse = fit_var_multiplier({1.0: per(0.5), 3.0: per(0.4)}).set_index("position_group")
    assert worse.loc["F", "multiplier"] == 1.0 and worse.loc["F", "note"] == "widening does not help"
    better = fit_var_multiplier({1.0: per(0.6), 1.5: per(0.72)}).set_index("position_group")
    assert better.loc["F", "multiplier"] == 1.5 and better.loc["F", "nested_coverage"] > 0.6


def test_multiplier_at_grid_edge_is_flagged():
    from fhdb.proj_backtest import fit_var_multiplier
    def per(cov):
        inside = [True] * int(100 * cov) + [False] * (100 - int(100 * cov))
        return pd.DataFrame({"position_group": "F", "season": [1, 2] * 50, "fp_p10": 0.0, "fp_p90": 1.0,
                             "actual": [0.5 if i else 5.0 for i in inside]})
    inner = fit_var_multiplier({1.0: per(0.6), 1.5: per(0.8), 2.0: per(0.95)}).set_index("position_group")
    edge = fit_var_multiplier({1.0: per(0.6), 1.5: per(0.7), 2.0: per(0.76)}).set_index("position_group")
    assert inner.loc["F", "note"] == "fitted" and edge.loc["F", "note"] == "fitted (grid edge: optimum may be higher)"


def test_careers_cut_at_target_season():
    from fhdb.proj_backtest import careers_before
    c = pd.DataFrame({"player_id": [1, 1, 1], "season": [20192020, 20222023, 20232024]})
    assert careers_before(c, 20222023).season.tolist() == [20192020]
