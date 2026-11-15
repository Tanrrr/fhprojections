"""A small synthetic league for projection tests: 3 completed seasons + a current season 20 games in."""
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import pandas as pd

from fhdb.proj_inputs import Constants
from fhdb.study import analyse
from tests.study_synth import make_everything

CURRENT_GAMES = 20


@dataclass
class World:
    panels: dict
    players: pd.DataFrame
    careers: pd.DataFrame
    constants: Constants
    schedule: pd.DataFrame
    rosters: pd.DataFrame
    current_season: int
    completed: list
    day_dates: list  # current-season game-day dates, in order


@lru_cache(maxsize=1)
def _base():
    panels, players, careers, seasons = make_everything()
    completed, cur = seasons[:-1], seasons[-1]
    t = analyse(panels, players, careers, completed)
    constants = Constants(rel=t["stat_reliability"], pers=t["stat_persistence"], age=t["age_curve"],
                          prospect_model=t["prospect_model"], equiv=t["league_equivalency"], rink=t["rink_bias"],
                          pp_moves=t["pp_share_moves"], goalie_findings=t["goalie_findings"])
    return panels, players, careers, constants, completed, cur


def make_world() -> World:
    panels, players, careers, constants, completed, cur = _base()
    tp = panels["team"]
    days = sorted(tp[tp.season == cur].date.unique())
    as_of = days[CURRENT_GAMES]
    games = tp[tp.season == cur].drop_duplicates("game_id")
    home = games[games.team_id == games.venue_id]
    schedule = pd.DataFrame({"game_id": home.game_id, "season": cur, "game_type": 2,
                             "date": pd.to_datetime(home.date).dt.date, "home_id": home.team_id, "away_id": home.opp_id,
                             "final": pd.to_datetime(home.date) < as_of})
    cut = {k: v[(v.season < cur) | (pd.to_datetime(v.date) < as_of)].copy() for k, v in panels.items()}
    last = cut["player"].sort_values("date").groupby("player_id").tail(1)
    rosters = pd.DataFrame({"player_id": last.player_id, "team_id": last.team_id,
                            "position": last.position_group.map({"F": "C", "D": "D"})})
    gl = cut["goalie"].sort_values("date").groupby("player_id").tail(1)
    rosters = pd.concat([rosters, pd.DataFrame({"player_id": gl.player_id, "team_id": gl.team_id, "position": "G"})],
                        ignore_index=True)
    return World(cut, players.copy(), careers, constants, schedule, rosters, cur, list(completed),
                 [pd.Timestamp(d).date() for d in days])


def as_of_after(w: World, games: int) -> date:
    return w.day_dates[games]


def _inputs(skaters, goalies, teams, games, **kw):
    import numpy as np
    from fhdb.proj_sim import ProjectionInputs
    return ProjectionInputs(skaters=skaters, goalies=goalies, teams=teams, games=games,
                            rink=pd.DataFrame(columns=["venue_id", "stat", "factor_shrunk"]),
                            spell_lengths=np.array([1]), pp_move=(0.0, np.zeros(0)), b2b_factor=1.0,
                            overrides=kw.get("overrides", []), var_multiplier={"F": 1.0, "D": 1.0, "G": 1.0})


def _games(n_games):
    from datetime import timedelta
    d0 = date(2027, 1, 1)
    return pd.DataFrame({"game_id": range(1, n_games + 1), "date": [d0 + timedelta(days=2 * i) for i in range(n_games)],
                         "home_id": [1 if i % 2 == 0 else 2 for i in range(n_games)],
                         "away_id": [2 if i % 2 == 0 else 1 for i in range(n_games)]})


def _teams(gf=(3.0, 3.0), env_var=0.0):
    """Team strength `gf` also sets offense (xgf_factor), which drives shots on the other team's goalie."""
    f = [g / 3.0 for g in gf]
    return pd.DataFrame({"team_id": [1, 2], "gf_pg": list(gf), "xgf60": [2.5, 2.5], "xga60": [2.5, 2.5], "sa60": [30.0, 30.0],
                         "env_var": env_var, "xgf_factor": f, "xga_factor": [1.0, 1.0]})


def fixed_inputs(n_games=40, toi=18.0, ev_points_rate=0.04, goal_share=0.4, talent_var=1e-12, env_var=0.0, n_players=1):
    from fhdb.proj_inputs import SKATER_RATES
    rows = []
    for pid in range(1, n_players + 1):
        r = {"player_id": pid, "team_id": 1, "position_group": "F", "toi_ev_pg": 0.8 * toi, "toi_pp_pg": 0.1 * toi,
             "toi_sh_pg": 0.1 * toi, "team_pp_min_pg": 5.0, "p_spell": 0.0, "env_ratio": 1.0}
        for k in SKATER_RATES:
            r[f"{k}_mean"], r[f"{k}_var"] = (ev_points_rate, talent_var) if k == "ev_points" else (0.01, 1e-12)
        r["ppp_mean"] = r["shp_mean"] = 0.0
        r["goal_share_mean"], r["goal_share_var"] = goal_share, 1e-12
        rows.append(r)
    goalies = pd.DataFrame({"player_id": [50, 60], "team_id": [1, 2], "start_share": 1.0, "sv_mean": 0.9, "sv_var": 1e-6,
                            "reported": True})
    return _inputs(pd.DataFrame(rows), goalies, _teams(env_var=env_var), _games(n_games))


def two_team_goalie_inputs(strong_gf=4.0, weak_gf=2.0, n_games=60):
    goalies = pd.DataFrame({"player_id": [50, 60], "team_id": [1, 2], "start_share": 1.0, "sv_mean": 0.9, "sv_var": 1e-6,
                            "reported": True})
    skaters = fixed_inputs(n_games=n_games).skaters.iloc[:0]
    return _inputs(skaters, goalies, _teams(gf=(strong_gf, weak_gf)), _games(n_games))


def example_scoring():
    from pathlib import Path
    from fhdb.proj_config import load_scoring
    return load_scoring(Path(__file__).resolve().parents[1] / "scoring.example.toml")


def fixed_to_date(inp):
    ids = list(inp.skaters.player_id) + list(inp.goalies[inp.goalies.reported].player_id)
    return pd.DataFrame({"player_id": ids, "G": 5.0, "A": 7.0, "W": 3.0})


def backtest_world(w: World, n_sims: int = 50):
    """Backtest the synthetic league's completed seasons (those with a prior season)."""
    from fhdb.proj_backtest import _backtest, schedule_from_team_panel
    full = _base()[0]
    sched = schedule_from_team_panel(full["team"])
    return _backtest(full, w.players, w.careers, sched, example_scoring(), n_sims, w.completed[1:], w.completed)
