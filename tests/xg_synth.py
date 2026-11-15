"""Synthetic shots shaped like `xg_arena.load_shots` output, for xG tests."""
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

NET_X = 89.0
TEAMS = (1, 2, 3, 4)
SHOTS_PER_GAME = 40


def _sigmoid(z):
    return 1 / (1 + math.exp(-z))


def make_shots(seasons: list[int], games_per_season: int, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    shots, games = [], []
    for season in seasons:
        rng = np.random.default_rng(seed + season)
        start = date(season // 10000, 10, 10)
        n_playoff = 16 if games_per_season >= 32 else max(1, games_per_season // 10)  # 16 = a decided Cup
        for g in range(games_per_season):
            gtype = 3 if g >= games_per_season - n_playoff else 2
            home, away = TEAMS[g % 4], TEAMS[(g + 1 + g // 4) % 4]
            if away == home:
                away = TEAMS[(g + 2) % 4]
            if gtype == 3:
                home, away = (1, 2) if g % 2 else (2, 1)
            gid = (season // 10000) * 1_000_000 + gtype * 10_000 + g
            gdate = start + timedelta(days=int(240 * g / games_per_season))
            games.append({"game_id": gid, "season": season, "game_type": gtype, "date": pd.Timestamp(gdate),
                          "home_id": home, "away_id": away,
                          "home_score": 3 if (gtype == 3 and home == 1) or (gtype == 2 and g % 2) else 1,
                          "away_score": 3 if (gtype == 3 and away == 1) or (gtype == 2 and not g % 2) else 1})
            prev = None
            for i in range(SHOTS_PER_GAME):
                team = home if rng.random() < 0.5 else away
                rebound = prev is not None and prev["shooter_team_id"] == team and rng.random() < 0.3
                d = float(rng.gamma(3, 10)) + 3 if not rebound else float(rng.uniform(3, 15))
                ang = float(rng.uniform(0, 80))
                sgn = 1 if rng.random() < 0.5 else -1
                x, y = NET_X - d * math.cos(math.radians(ang)), sgn * d * math.sin(math.radians(ang))
                goal = rng.random() < _sigmoid(0.5 - 0.1 * d + (0.8 if rebound else 0))
                t = 30 * i + (0 if not rebound else 0) + 1
                if rebound:
                    px, py, pdt, ptype, psame = prev["x"], prev["y"], 2, "shot-on-goal", True
                    t = prev["game_seconds"] + 2
                else:
                    px, py = float(rng.uniform(-80, 80)), float(rng.uniform(-40, 40))
                    pdt, ptype, psame = int(rng.integers(1, 30)), str(rng.choice(["faceoff", "hit", "takeaway"])), bool(rng.random() < 0.5)
                hand = "L" if rng.random() < 0.6 else "R"
                row = {"game_id": gid, "event_id": i + 1, "season": season, "game_type": gtype, "period": 1 + min(2, i // 14),
                       "game_seconds": t, "type": "goal" if goal else ("shot-on-goal" if rng.random() < 0.7 else "missed-shot"),
                       "is_goal": bool(goal), "shooter_id": team * 100 + int(rng.integers(0, 12)), "shooter_team_id": team,
                       "goalie_id": (away if team == home else home) * 1000,
                       "shot_type": str(rng.choice(["wrist", "snap", "slap", "backhand", "tip-in"])),
                       "miss_reason": None, "shooter_hand": hand, "x": x, "y": y, "is_block_location": False,
                       "distance": d, "angle": ang, "off_wing": (hand == "L" and y < 0) or (hand == "R" and y > 0),
                       "strength": "5v5", "is_pp": False, "is_sh": False, "empty_net": False,
                       "score_diff": int(rng.integers(-2, 3)), "prev_type": ptype, "prev_same_team": psame,
                       "prev_x": px, "prev_y": py, "prev_dt": pdt, "prev_dist": math.hypot(x - px, y - py),
                       "home_id": home, "date": pd.Timestamp(gdate)}
                shots.append(row)
                prev = row
    return pd.DataFrame(shots), pd.DataFrame(games)
