from datetime import date

import pandas as pd
import pytest

from fhdb.study import StudyError, analyse, run
from tests.study_helpers import fixture_db
from tests.study_synth import make_everything


def test_analyse_end_to_end_synthetic():
    out = analyse(*make_everything())
    for k in ("rink_bias", "stat_reliability", "stat_persistence", "ros_validation", "age_curve",
              "league_equivalency", "prospect_model", "goalie_findings"):  # prospect_effect cells need n >= 30
        assert k in out and len(out[k]) > 0, k
    assert {"F", "D", "G", "team"} <= set(out["stat_reliability"].position)


def test_refuses_with_too_few_seasons(tmp_path):
    db = fixture_db(tmp_path, [2023020007])
    with pytest.raises(StudyError, match="need 5 completed seasons"):
        run(db, tmp_path / "r.md", date(2026, 11, 14))


def test_age_and_breakout_use_completed_seasons_only(monkeypatch):
    from fhdb import study
    panels, players, careers, completed = make_everything()
    cur = panels["player"][panels["player"].season == completed[-1]].copy()
    cur = cur[cur.date < cur.date.min() + pd.Timedelta(days=20)].assign(season=completed[-1] + 10001)
    panels = {**panels, "player": pd.concat([panels["player"], cur], ignore_index=True)}  # in-progress season
    seen = []
    real_age = study.age_curves
    monkeypatch.setattr(study, "age_curves", lambda p, *a, **k: seen.append(set(p["player"].season)) or real_age(p, *a, **k))
    monkeypatch.setattr(study, "breakout", lambda panel, *a, **k: seen.append(set(panel.season)) or (pd.DataFrame(), pd.DataFrame()))
    monkeypatch.setattr(study, "validate", lambda *a, **k: (pd.DataFrame(), pd.DataFrame(), pd.DataFrame()))
    study.analyse(panels, players, careers, completed)
    assert seen and all(s <= set(completed) for s in seen)


def test_games_to_half_signal_counts_games_without_exposure():
    from fhdb.study import _den_per_game
    from fhdb.study_data import STAT_BY_NAME
    p = pd.DataFrame({"player_id": 1, "season": 20232024, "position_group": "F", "games": 1,
                      "toi_pp_min": [2.0, 0.0] * 6, "ppp": 0})
    rel = pd.DataFrame([{"stat": "ppp", "position": "F"}])
    assert _den_per_game({"player": p}, rel, (STAT_BY_NAME["ppp"],), [20232024]).iloc[0] == 1.0
