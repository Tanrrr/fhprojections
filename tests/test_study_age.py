import numpy as np
import pandas as pd

from fhdb.study_age import age_curves, age_on
from fhdb.study_reliability import reliability


def _synthetic_aging():
    """Goals talent grows 4%/yr to 26 then falls 5%/yr. Teams foresee decline: a player whose next-season
    talent would be below replacement doesn't play it (survivor bias)."""
    rng = np.random.default_rng(1)
    rows, players = [], []
    for pid in range(900):
        born = int(rng.integers(1985, 2001))
        players.append({"player_id": pid, "birth_date": pd.Timestamp(f"{born}-03-15"), "position": "C", "draft_overall": 50})
        base = rng.gamma(16, 0.04 / 16)
        for start in range(max(2010, born + 20), 2026):
            age = start + 1 - born
            mult = 1.04 ** (min(age, 26) - 20) * 0.95 ** max(age - 26, 0)
            talent = base * mult
            if age >= 27 and talent < 0.035:
                break
            season = start * 10000 + start + 1
            toi = rng.uniform(12, 18, 40)
            goals = rng.poisson(talent * toi)
            for g in range(40):
                rows.append({"player_id": pid, "season": season, "game_id": season * 10000 + pid * 50 + g,
                             "date": pd.Timestamp(f"{start}-10-10") + pd.Timedelta(days=4 * g), "position_group": "F",
                             "toi_min": toi[g], "goals": goals[g], "games": 1})
    panel = pd.DataFrame(rows)
    r = reliability(panel, "goals", "toi_min")
    rel = pd.DataFrame([{"stat": "goals", "position": "F", "K": r["K_mom"], "mean": r["mean"]}])
    empty = pd.DataFrame(columns=["season", "player_id", "started"])
    return {"player": panel, "goalie": empty, "team": empty}, pd.DataFrame(players), rel


def test_curve_shape_and_survivor_correction():
    curves = age_curves(*_synthetic_aging(), stats=("goals",))
    c = curves[(curves.stat == "goals") & (curves.position == "F")].set_index("age")
    assert c.loc[22, "delta_uncorrected"] > 0 and c.loc[31, "delta"] < 0
    assert c.loc[33, "delta"] < c.loc[33, "delta_uncorrected"]  # correction makes old age harsher


def test_missing_birth_date_and_undrafted():
    panels, players, rel = _synthetic_aging()
    players.loc[players.index[:5], "birth_date"] = None
    players.loc[players.index[:5], "draft_overall"] = None
    out = age_curves(panels, players, rel, stats=("goals",))
    assert len(out) > 0 and np.isnan(age_on(20232024, None))
