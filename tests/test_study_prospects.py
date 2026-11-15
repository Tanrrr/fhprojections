import numpy as np
import pandas as pd

from fhdb.study_prospects import breakout, league_equivalency
from fhdb.study_reliability import reliability


def _row(pid, season, league, gp, ppg):
    return {"player_id": pid, "season": season, "league": league, "team": "T", "gp": gp, "goals": None,
            "assists": None, "points": ppg * gp, "gaa": None, "sv_pct": None}


def _synthetic_careers(extra_isolated_league=None):
    """LX ppg x0.4 -> NHL (200 transitions); LY ppg x0.5 -> LX (80); LY -> NHL only 10."""
    rng = np.random.default_rng(0)
    rows, players, pid = [], [], 0
    for kind, n in (("LX", 200), ("LY", 80), ("LYdirect", 10)):
        for _ in range(n):
            pid += 1
            players.append({"player_id": pid, "birth_date": pd.Timestamp("1995-08-01"), "position": "C", "draft_overall": 50})
            x = rng.uniform(0.5, 1.5)
            if kind == "LX":
                rows += [_row(pid, 20152016, "LX", 60, x), _row(pid, 20162017, "NHL", 70, 0.4 * x)]
            elif kind == "LY":
                rows += [_row(pid, 20142015, "LY", 60, x), _row(pid, 20152016, "LX", 60, 0.5 * x)]
            else:
                rows += [_row(pid, 20152016, "LY", 60, x), _row(pid, 20162017, "NHL", 70, 0.2 * x)]
    if extra_isolated_league:
        for _ in range(40):
            pid += 1
            players.append({"player_id": pid, "birth_date": pd.Timestamp("1995-08-01"), "position": "C", "draft_overall": 50})
            rows.append(_row(pid, 20152016, extra_isolated_league, 50, 1.0))
    return pd.DataFrame(rows), pd.DataFrame(players)


def test_direct_and_chained_factors():
    careers, players = _synthetic_careers()
    e = league_equivalency(careers, players).set_index(["league", "position"])
    assert abs(e.loc[("LX", "F"), "factor"] - 0.4) < 0.04 and e.loc[("LX", "F"), "via"] == "direct"
    assert abs(e.loc[("LY", "F"), "factor"] - 0.2) < 0.03 and e.loc[("LY", "F"), "via"] == "LX"


def test_unreachable_league_has_no_factor():
    careers, players = _synthetic_careers(extra_isolated_league="LZ")
    e = league_equivalency(careers, players).set_index(["league", "position"])
    assert np.isnan(e.loc[("LZ", "F"), "factor"]) and e.loc[("LZ", "F"), "via"] == "none"


def _synthetic_breakout():
    """400 top-10 picks with high NHLe gain +0.10 ppg beyond the (flat) age curve; 800 others gain nothing."""
    rng = np.random.default_rng(2)
    rows, players, careers = [], [], []
    for pid in range(1200):
        elite = pid < 400
        players.append({"player_id": pid, "birth_date": pd.Timestamp("2000-08-01"), "position": "C",
                        "draft_overall": 5 if elite else int(rng.integers(20, 200))})
        nhle = 1.5 if elite else rng.uniform(0.1, 1.0)
        careers.append(_row(pid, 20192020, "LX", 60, nhle / 0.4))
        talent = rng.uniform(0.2, 1.0)
        for season, extra in ((20212022, 0.0), (20222023, 0.10 if elite else 0.0)):
            pts = rng.poisson(talent + extra, 82)
            start = pd.Timestamp(f"{season // 10000}-10-10")
            for g in range(82):
                rows.append({"player_id": pid, "season": season, "game_id": season * 10000 + g, "position_group": "F",
                             "date": start + pd.Timedelta(days=2 * g), "points": pts[g], "toi_min": 15.0, "games": 1})
    panel = pd.DataFrame(rows)
    rel = []
    for stat, den in (("points_pg", "games"), ("points", "toi_min")):
        r = reliability(panel, "points", den)
        rel.append({"stat": stat, "position": "F", "K": r["K_mom"], "mean": r["mean"], "talent_sd": r["talent_sd"]})
    equiv = pd.DataFrame([{"league": "LX", "position": "F", "factor": 0.4}])
    age = pd.DataFrame(columns=["stat", "position", "age", "delta"])
    return panel, pd.DataFrame(careers), pd.DataFrame(players), equiv, age, pd.DataFrame(rel)


def test_elite_tier_breaks_out():
    effect, _ = breakout(*_synthetic_breakout())
    top = effect[(effect.stat == "points_pg") & effect.tier.str.startswith("1-10|high")]
    assert 0.05 < top.extra_delta.mean() < 0.15


def test_short_last_tercile_merges_into_previous():
    from fhdb.study_prospects import _merge_terciles
    g = pd.DataFrame({"tercile": ["low"] * 40 + ["high"] * 10})
    assert [(label, len(h)) for label, h in _merge_terciles(g)] == [("low+high", 50)]


def test_cell_below_minimum_after_merging_is_dropped():
    from fhdb.study_prospects import _merge_terciles
    assert _merge_terciles(pd.DataFrame({"tercile": ["low"] * 4 + ["high"] * 3})) == []
