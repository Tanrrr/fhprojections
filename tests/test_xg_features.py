import pandas as pd
import pytest

from fhdb.xg_features import FEATURES, SHOT_KINDS, add_features


def _rows() -> pd.DataFrame:
    base = {"angle": 20.0, "x_adj": 70.0, "distance_adj": 20.0, "off_wing": True, "shooter_hand": "L",
            "shot_type": "wrist", "prev_same_team": True, "empty_net": False, "score_diff": 5,
            "period": 5, "game_seconds": 100, "game_type": 2, "strength": "5v4", "x": 70.0}
    rows = [
        {**base, "y": 5.0, "y_adj": 5.0, "prev_type": "faceoff", "prev_x": 69.0, "prev_y": 22.0, "prev_dt": 8, "prev_dist": 17.0},
        {**base, "y": -6.0, "y_adj": -6.0, "prev_type": "shot-on-goal", "prev_x": 60.0, "prev_y": 10.0, "prev_dt": 2, "prev_dist": 18.9},
        {**base, "y": 4.0, "y_adj": 4.0, "prev_type": "takeaway", "prev_x": 0.0, "prev_y": 3.0, "prev_dt": 3, "prev_dist": 70.0},
        {**base, "y": 4.0, "y_adj": 4.0, "prev_type": "penalty", "prev_x": 50.0, "prev_y": 3.0, "prev_dt": 10, "prev_dist": 20.0,
         "strength": None},
    ]
    return pd.DataFrame(rows)


def test_rebound_rush_crossed_flags():
    f = add_features(_rows())
    assert list(f.is_rebound) == [0, 1, 0, 0]
    assert list(f.is_rush) == [0, 0, 1, 0]
    assert f.crossed[1] == 1 and f.angle_change[1] > 0 and f.angle_change[0] == 0
    assert f.speed[1] == pytest.approx(_rows().prev_dist[1] / 2)
    assert set(FEATURES) <= set(f.columns)
    assert f.score_capped[0] == 3 and f.period_capped[0] == 4 and pd.isna(f.skaters_for[3]) and f.skaters_for[0] == 5


def test_categorical_codes_stable():
    a = add_features(_rows().assign(shot_type="wrist"))
    b = add_features(_rows().assign(shot_type=["wrist", "cradle", "wrist", "made-up"]))
    assert list(a.shot_type.cat.categories) == list(b.shot_type.cat.categories) == list(SHOT_KINDS)
    assert a.shot_type.cat.codes[0] == b.shot_type.cat.codes[0]
    assert pd.isna(b.shot_type[3])
