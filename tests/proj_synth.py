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
