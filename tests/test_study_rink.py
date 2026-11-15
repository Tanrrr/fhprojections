import numpy as np
import pandas as pd

from fhdb.study_rink import rink_adjust, rink_factors


def _synthetic_hits() -> pd.DataFrame:
    """8 teams, each hosts 20 games; ~30 hits per team-game, recorded x1.5 at venue 1."""
    rng = np.random.default_rng(0)
    rows, gid = [], 0
    for home in range(1, 9):
        for _ in range(20):
            away = int(rng.choice([t for t in range(1, 9) if t != home]))
            gid += 1
            for team in (home, away):
                hits = rng.poisson(30 * (1.5 if home == 1 else 1.0))
                rows.append({"game_id": gid, "season": 20232024, "date": pd.Timestamp("2023-10-10") + pd.Timedelta(days=gid),
                             "player_id": team * 100, "team_id": team, "venue_id": home, "position_group": "F",
                             "toi_min": 300.0, "hits": hits, "blocks": rng.poisson(15), "takeaways": rng.poisson(5),
                             "giveaways": rng.poisson(8), "games": 1})
    return pd.DataFrame(rows)


def test_inflated_rink_recovered_and_adjusted():
    panel = _synthetic_hits()
    f = rink_factors(panel)
    hits = f[f.stat == "hits"].set_index("venue_id")
    assert 1.35 < hits.loc[1, "factor"] < 1.65 and hits.drop(1).factor.between(0.85, 1.15).all()
    adj = rink_adjust(panel, f)
    at1 = adj.venue_id == 1
    assert abs(adj.loc[at1, "hits"].sum() / panel.loc[at1, "hits"].sum() - 1 / hits.loc[1, "factor_shrunk"]) < 1e-9
