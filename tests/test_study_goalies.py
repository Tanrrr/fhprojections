import numpy as np
import pandas as pd

from fhdb.study_goalies import goalie_findings


def _synthetic_goalies(goalie_effect=0.0):
    """32 teams of very different strength; each has a 70% starter and a backup. Wins come from team strength
    (and luck); goalie skill adds `goalie_effect` goals saved per game."""
    rng = np.random.default_rng(3)
    trows, grows = [], []
    for team in range(32):
        s = rng.normal(0, 1.0)
        skill = {team * 10 + 1: rng.normal(0, goalie_effect or 1e-9), team * 10 + 2: rng.normal(0, goalie_effect or 1e-9)}
        for g in range(82):
            gid, date = team * 1000 + g, pd.Timestamp("2023-10-10") + pd.Timedelta(days=2 * g)
            goalie = team * 10 + (1 if rng.random() < 0.7 else 2)
            xga = max(0.5, 3 - s / 2)
            ga = rng.poisson(max(0.2, xga - skill[goalie]))
            gf = rng.poisson(max(0.5, 3 + s / 2))
            trows.append({"game_id": gid, "season": 20232024, "date": date, "team_id": team, "gf": gf, "ga": ga, "games": 1})
            grows.append({"game_id": gid, "season": 20232024, "date": date, "player_id": goalie, "team_id": team,
                          "started": True, "toi_min": 60.0, "shots_against": 30, "saves": 30 - ga, "ga": ga, "xga": xga,
                          "gsax": xga - ga, "unblocked_against": 45, "win": int(gf > ga), "shutout": int(ga == 0),
                          "games": 1})
    return pd.DataFrame(grows), pd.DataFrame(trows), [20232024]


def test_team_driven_wins_detected():
    g, t, completed = _synthetic_goalies(goalie_effect=0.0)
    f = goalie_findings(g, t, completed).set_index("finding")
    assert f.loc["wins_team_share", "value"] > 0.8
