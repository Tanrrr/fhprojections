import numpy as np
import pandas as pd

from fhdb.proj_inputs import availability, env_ratio, goalie_inputs, skater_role, team_context
from tests.proj_synth import as_of_after, make_world

P = 101  # a team-1 forward in the synthetic league


def _as_of(w):
    return as_of_after(w, 20)


def traded_world():
    w = make_world()
    p = w.panels["player"]
    mine = p[(p.player_id == P) & (p.season == w.current_season)].sort_values("date")
    p.loc[mine.index[-5:], "team_id"] = 2
    return w


def test_traded_player_projects_on_new_team():
    w = traded_world()
    role, _ = skater_role(w.panels["player"], w.constants, _as_of(w), w.current_season, w.rosters)
    assert role.set_index("player_id").loc[P, "team_id"] == 2
    teams = team_context(w.panels["team"], w.constants, _as_of(w), w.current_season)
    ratio = env_ratio(w.panels["player"], teams, role)
    assert np.isfinite(ratio.loc[P])


def three_goalie_world():
    w = make_world()
    w.rosters = pd.concat([w.rosters[~((w.rosters.position == "G") & (w.rosters.team_id == 4))],
                           pd.DataFrame([{"player_id": 999, "team_id": 1, "position": "G"}])], ignore_index=True)
    w.panels["goalie"] = w.panels["goalie"][w.panels["goalie"].team_id != 4]
    return w


def test_goalie_shares_sum_to_one_and_replacement():
    w = three_goalie_world()
    g, b2b = goalie_inputs(w.panels["goalie"], w.rosters, w.constants, _as_of(w), w.current_season)
    assert np.allclose(g.groupby("team_id").start_share.sum(), 1.0)
    assert (g[g.team_id == 4].player_id < 0).all() and (g[g.team_id == 1].player_id == 999).any()
    assert 0 <= b2b <= 1.5


def test_spells_are_clumpy():
    w = make_world()
    p = w.panels["player"]
    mine = p[(p.player_id == P) & (p.season == w.completed[-1])].sort_values("date")
    p = p.drop(mine.index[10:16])                      # a 6-game absence mid-season
    avail, lengths = availability(p, w.schedule, _as_of(w), w.current_season)
    assert 6 in lengths.tolist()
    a = avail.set_index("player_id").p_spell
    assert a.loc[P] > a.drop(P).median()


def test_team_rates_are_per_60():
    w = make_world()
    t = team_context(w.panels["team"], w.constants, _as_of(w), w.current_season)
    assert 25 < t.sa60.mean() < 35          # synthetic teams allow ~30 shots per 60
    assert 1.0 < t.xgf60.mean() < 5.0       # xG per 60, not per minute


def test_team_stat_without_talent_signal_falls_back_to_league_mean():
    w = make_world()
    rel = w.constants.rel.copy()
    rel.loc[(rel.stat == "sa60") & (rel.position == "team"), "K"] = np.nan
    from dataclasses import replace
    t = team_context(w.panels["team"], replace(w.constants, rel=rel), _as_of(w), w.current_season)
    mu = rel[(rel.stat == "sa60") & (rel.position == "team")].iloc[0]["mean"] * 60
    assert np.allclose(t.sa60, mu)


def test_goalie_without_talent_signal_gets_league_save_pct():
    from dataclasses import replace
    w = make_world()
    rel = w.constants.rel.copy()
    rel.loc[(rel.stat == "sv_pct") & (rel.position == "G"), "K"] = np.nan
    g, _ = goalie_inputs(w.panels["goalie"], w.rosters, replace(w.constants, rel=rel), _as_of(w), w.current_season)
    mu = rel[(rel.stat == "sv_pct") & (rel.position == "G")].iloc[0]["mean"]
    assert np.allclose(g.sv_mean, mu) and np.isfinite(g.sv_var).all()


def test_absence_to_season_end_and_current_absence_count():
    w = make_world()
    p = w.panels["player"]
    s = w.completed[-1]
    mine = p[(p.player_id == P) & (p.season == s)].sort_values("date")
    p = p.drop(mine.index[30:])                                   # sent down / season over after 30 games
    cur = p[(p.player_id == P + 1) & (p.season == w.current_season)].sort_values("date")
    p = p.drop(cur.index[-8:])                                    # currently out: missed his team's last 8 games
    avail, lengths = availability(p, w.schedule, _as_of(w), w.current_season)
    a = avail.set_index("player_id")
    assert 52 in lengths.tolist()                                 # 82 - 30 team games missed to season end
    assert a.loc[P, "p_spell"] > a.drop([P, P + 1]).p_spell.median()
    assert a.loc[P + 1, "out_now"] == 8 and a.drop(P + 1).out_now.max() == 0


def test_games_without_a_toi_split_are_left_out_not_counted_as_zero():
    from dataclasses import replace
    from fhdb.proj_inputs import skater_talent
    w = make_world()
    rel = w.constants.rel.copy()   # real-data role constants: TOI is half signal after ~1 game
    rel.loc[rel.stat == "toi_ev_pg", ["K", "talent_sd"]] = [1.0, 2.3]
    w.constants = replace(w.constants, rel=rel)
    base, _ = skater_role(w.panels["player"], w.constants, _as_of(w), w.current_season, w.rosters)
    p = w.panels["player"].copy()
    mine = p[(p.player_id == P) & (p.season == w.current_season)].index[:3]
    p.loc[mine, ["toi_ev_min", "toi_pp_min", "toi_sh_min"]] = np.nan          # shift chart missing for 3 games
    role, _ = skater_role(p, w.constants, _as_of(w), w.current_season, w.rosters)
    b, r = base.set_index("player_id").loc[P], role.set_index("player_id").loc[P]
    assert abs(r.toi_ev_pg - b.toi_ev_pg) < 0.3
    t0 = skater_talent(w.panels["player"], w.players, w.careers, w.constants, _as_of(w), w.current_season, w.rosters)
    t1 = skater_talent(p, w.players, w.careers, w.constants, _as_of(w), w.current_season, w.rosters)
    assert t1.set_index("player_id").loc[P, "ev_points_mean"] < 1.15 * t0.set_index("player_id").loc[P, "ev_points_mean"]


def test_rostered_veteran_with_no_games_this_season_starts_out():
    from fhdb.proj_sim import build_inputs
    w = make_world()
    p = w.panels["player"]
    w.panels = {**w.panels, "player": p[~((p.player_id == P) & (p.season == w.current_season))]}   # on LTIR since day 1
    inp = build_inputs(w.panels, w.players, w.careers, w.constants, w.schedule, w.rosters, _as_of(w), w.current_season,
                       None, [])
    s = inp.skaters.set_index("player_id")
    assert s.loc[P, "out_now"] == 20 and s.drop(P).out_now.max() < 20
