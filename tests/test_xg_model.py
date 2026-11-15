from datetime import date

import numpy as np
import pandas as pd
import pytest

from fhdb.xg_arena import arena_adjust
from fhdb.xg_features import add_features
from fhdb.xg_model import completed_seasons, drift_shift, flurry, score_loso
from tests.xg_synth import make_shots


def test_completed_requires_playoffs_and_age():
    g = pd.DataFrame({"season": [20232024, 20232024, 20242025, 20262027],
                      "game_type": [2, 3, 2, 2],
                      "date": pd.to_datetime(["2024-01-01", "2024-06-01", "2025-01-01", "2026-10-20"])})
    assert completed_seasons(g, date(2026, 11, 14)) == [20232024]  # 2024-25 partial (no playoffs), 2026-27 current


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
