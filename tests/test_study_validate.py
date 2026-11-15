import pandas as pd

from fhdb import study_validate
from fhdb.study_data import STAT_BY_NAME
from fhdb.study_validate import validate
from tests.study_synth import make_rate_panel

GOALS = (STAT_BY_NAME["goals"],)


def _synthetic_three_seasons(games_last_season=82):
    seasons = (20202021, 20212022, 20222023, 20232024)  # 4: dropping any one season still leaves consecutive pairs for rho
    p = make_rate_panel(n_players=300, seasons=seasons, games=(82, 82, 82, games_last_season), rho=0.9)
    panel = p.rename(columns={"num": "goals", "den": "toi_min"}).assign(position_group="F", games=1)
    players = pd.DataFrame({"player_id": panel.player_id.unique(), "birth_date": None})
    empty = pd.DataFrame(columns=["season", "player_id", "started"])
    return {"player": panel, "goalie": empty, "team": empty}, players, list(seasons)


def test_shrunk_beats_raw_on_stable_talent():
    panels, players, completed = _synthetic_three_seasons()
    val, _, _ = validate(panels, players, completed, GOALS)
    v = val[(val.stat == "goals") & (val.cut == 10)].set_index("method")
    assert v.loc["shrunk", "rmse"] < v.loc["raw", "rmse"] and v.loc["shrunk", "rmse"] <= v.loc["last_season", "rmse"] * 1.02


def test_constants_never_fitted_on_target_season(monkeypatch):
    seen = []
    real = study_validate.fit_constants
    monkeypatch.setattr(study_validate, "fit_constants", lambda p, pl, s, *a: seen.append(s) or real(p, pl, s, *a))
    panels, players, completed = _synthetic_three_seasons()
    validate(panels, players, completed, GOALS)
    assert seen and all(t not in s for t, s in zip(completed[1:], seen))


def test_short_season_cells_listed():
    panels, players, completed = _synthetic_three_seasons(games_last_season=48)
    _, skipped, _ = validate(panels, players, completed, GOALS)
    assert ((skipped.season == completed[-1]) & (skipped.cut == 60)).any()
