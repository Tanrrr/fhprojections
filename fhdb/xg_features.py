"""Pre-shot xG features. Inputs are `arena_adjust` output; prev_* coordinates are in the shooter's frame."""
import numpy as np
import pandas as pd

from fhdb.xg_arena import NET_X

SHOT_KINDS = ("wrist", "snap", "slap", "backhand", "tip-in", "deflected", "wrap-around", "bat", "between-legs",
              "poke", "cradle")
PREV_KINDS = ("faceoff", "hit", "shot-on-goal", "blocked-shot", "missed-shot", "giveaway", "takeaway",
              "delayed-penalty", "penalty", "stoppage", "goal")
REBOUND_S, RUSH_S, CROSSED_S = 3, 4, 3
BLUE_LINE_X = 25.0
SCORE_CAP = 3

FEATURES = ["distance_adj", "angle", "x_adj", "y_adj", "off_wing", "shoots_left", "shot_type", "prev_type",
            "prev_same_team", "prev_dt", "prev_dist", "speed", "lateral", "is_rebound", "angle_change", "is_rush",
            "crossed", "skaters_for", "skaters_against", "empty_net", "score_capped", "period_capped",
            "game_seconds", "is_playoff"]
CATEGORICAL = ["shot_type", "prev_type"]


def _flag(cond: pd.Series) -> pd.Series:
    return cond.fillna(False).astype(float)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    f = df.copy()
    dt = f["prev_dt"].astype(float)
    prev_angle = np.abs(np.degrees(np.arctan2(f["prev_y"].astype(float), NET_X - f["prev_x"].astype(float))))
    f["speed"] = f["prev_dist"].astype(float) / np.maximum(dt, 1)
    f["lateral"] = (f["y"].astype(float) - f["prev_y"].astype(float)).abs()
    f["is_rebound"] = _flag(f["prev_type"].isin(["shot-on-goal", "missed-shot"]) & (f["prev_same_team"] == True)  # noqa: E712
                            & (dt <= REBOUND_S))
    f["angle_change"] = np.where(f["is_rebound"] == 1, (f["angle"].astype(float) - prev_angle).abs(), 0.0)
    f["is_rush"] = _flag((f["prev_x"].astype(float) < BLUE_LINE_X) & (dt <= RUSH_S))
    y, py = np.sign(f["y"].astype(float)), np.sign(f["prev_y"].astype(float))
    f["crossed"] = _flag((y != 0) & (py != 0) & (y != py) & (dt <= CROSSED_S))
    parts = f["strength"].str.split("v", expand=True) if f["strength"].notna().any() else None
    f["skaters_for"] = pd.to_numeric(parts[0], errors="coerce") if parts is not None else np.nan
    f["skaters_against"] = pd.to_numeric(parts[1], errors="coerce") if parts is not None else np.nan
    f["score_capped"] = f["score_diff"].clip(-SCORE_CAP, SCORE_CAP)
    f["period_capped"] = f["period"].clip(upper=4)
    f["is_playoff"] = (f["game_type"] == 3).astype(float)
    f["shoots_left"] = f["shooter_hand"].map({"L": 1.0, "R": 0.0})
    for col in ("off_wing", "prev_same_team", "empty_net"):
        f[col] = f[col].astype(float)
    for col, kinds in (("shot_type", SHOT_KINDS), ("prev_type", PREV_KINDS)):  # fixed codes across folds
        f[col] = pd.Categorical(f[col].where(f[col].isin(kinds)), categories=kinds)
    return f
