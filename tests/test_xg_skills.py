import numpy as np
import pandas as pd

from fhdb.xg_skills import fit_skills, skill_tables


def _synthetic() -> pd.DataFrame:
    """Goalie 1: true gamma -0.4 over ~3,000 shots. Shooter 99: 5 shots, all goals. Everyone else average."""
    rng = np.random.default_rng(0)
    n = 9000
    xg = rng.uniform(0.02, 0.2, n)
    goalie = rng.choice([1, 2, 3], n)
    z = np.log(xg / (1 - xg)) + np.where(goalie == 1, -0.4, 0.0)
    df = pd.DataFrame({"season": rng.choice([20222023, 20232024], n), "shooter_id": rng.integers(10, 60, n),
                       "goalie_id": goalie.astype(float), "xg_cal": xg, "empty_net": False,
                       "is_goal": rng.random(n) < 1 / (1 + np.exp(-z))})
    extra = pd.DataFrame({"season": 20232024, "shooter_id": 99, "goalie_id": 2.0, "xg_cal": 0.1,
                          "empty_net": False, "is_goal": True}, index=range(n, n + 5))
    return pd.concat([df, extra])


def test_recovers_goalie_and_shrinks_small_shooter():
    df = _synthetic()
    shooters, goalies = fit_skills(df, 30, 30)
    assert -0.55 < goalies[1] < -0.25
    assert 0 < shooters[99] < 0.5


def test_gsax_sign_and_window_rows():
    s, g, adj = skill_tables(_synthetic(), 30, 30)
    row = g[(g.player_id == 1) & (g.window == "pooled")].iloc[0]
    assert row.gsax > 0  # gamma < 0: saves more than expected
    assert set(g.window) >= {"pooled", "20232024"}


def test_null_goalie_is_skipped():
    df = _synthetic()
    df.loc[df.index[:10], "goalie_id"] = None
    _, _, adj = skill_tables(df, 30, 30)
    assert np.allclose(adj[df.index[:10]], df.xg_cal[:10])
