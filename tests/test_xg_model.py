from datetime import date

import numpy as np
import pandas as pd
import pytest

from fhdb.xg_arena import arena_adjust
from fhdb.xg_features import add_features
from fhdb.xg_model import completed_seasons, drift_shift, flurry, score_loso
from tests.xg_synth import make_shots


def _season(season: int, playoff_wins_for_champ: int) -> pd.DataFrame:
    y = season // 10000
    reg = {"season": season, "game_type": 2, "date": pd.Timestamp(f"{y + 1}-01-01"), "home_id": 1, "away_id": 2,
           "home_score": 3, "away_score": 1}
    po = [{**reg, "game_type": 3, "date": pd.Timestamp(f"{y + 1}-05-{1 + i % 28:02d}")} for i in range(playoff_wins_for_champ)]
    return pd.DataFrame([reg, *po])


def test_completed_requires_decided_cup_and_age():
    g = pd.concat([_season(20222023, 16),                    # done
                   _season(20232024, 9),                     # backfill stopped mid-playoffs: Cup not decided
                   _season(20242025, 0),                     # no playoffs downloaded yet
                   _season(20262027, 16).assign(date=pd.Timestamp("2026-10-20"))])  # current season
    assert completed_seasons(g, date(2026, 11, 14)) == [20222023]


def test_loso_never_trains_on_scored_season(tmp_path):
    shots, _ = make_shots([20212022, 20222023, 20232024, 20262027], games_per_season=60)
    feat = add_features(arena_adjust(shots)[0])
    scores, folds = score_loso(feat, [20212022, 20222023, 20232024], tmp_path)
    assert len(scores) == len(feat) and scores[["game_id", "event_id"]].duplicated().sum() == 0
    for s, trained in folds.items():
        assert s not in trained
    assert set(scores[scores.season == 20262027].fold) == {0}
    assert scores.xg.between(0, 1).all()
    assert (tmp_path / "features.json").exists()


def test_drift_shift_hits_goal_total():
    xg = np.full(1000, 0.05)
    d = drift_shift(xg, 60)
    assert (1 / (1 + np.exp(-(np.log(xg / (1 - xg)) + d)))).sum() == pytest.approx(60, rel=1e-4)


def test_flurry_discounts_chain():
    df = pd.DataFrame({"game_id": [1, 1, 1, 1], "period": [1, 1, 1, 1], "shooter_team_id": [7, 7, 7, 8],
                       "game_seconds": [10, 12, 14, 15], "xg_cal": [0.1, 0.2, 0.3, 0.4]})
    assert flurry(df).tolist() == pytest.approx([0.1, 0.2 * 0.9, 0.3 * 0.9 * 0.8, 0.4])
