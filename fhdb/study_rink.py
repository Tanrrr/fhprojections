"""Arena scorer bias for hits / blocks / takeaways / giveaways: what a rink records vs what the same teams
record elsewhere. Factors are shrunk toward 1.0 with the generic reliability K."""
import numpy as np
import pandas as pd

from fhdb.study_data import RINK_STATS
from fhdb.study_reliability import reliability, shrink

KEY = ["venue_id", "season"]


def _team_games(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.groupby(["game_id", "season", "venue_id", "team_id"], as_index=False)[
        [*RINK_STATS, "toi_min"]].sum()


def _expected(tg: pd.DataFrame, stat: str) -> pd.Series:
    """Each team-game's events at that team's rate in its games at *other* venues that season."""
    team = tg.groupby(["season", "team_id"])[[stat, "toi_min"]].transform("sum")
    at_venue = tg.groupby(["season", "team_id", "venue_id"])[[stat, "toi_min"]].transform("sum")
    minutes_elsewhere = team["toi_min"] - at_venue["toi_min"]
    rate = (team[stat] - at_venue[stat]) / minutes_elsewhere.where(minutes_elsewhere > 0)
    return rate * tg["toi_min"]


def rink_factors(panel: pd.DataFrame) -> pd.DataFrame:
    tg = _team_games(panel)
    out = []
    for stat in RINK_STATS:
        d = tg.assign(obs=tg[stat], exp=_expected(tg, stat)).dropna(subset=["exp"])
        k = reliability(d, "obs", "exp", tuple(KEY), "rate")
        K = k["K_mom"] if np.isfinite(k["K_mom"]) else k["K_split"]
        v = d.groupby(KEY).agg(obs=("obs", "sum"), exp=("exp", "sum"), n_games=("game_id", "nunique")).reset_index()
        v["factor"] = v.obs / v.exp
        v["factor_shrunk"] = shrink(v.obs, v.exp, 1.0, K) if np.isfinite(K) else 1.0
        nxt = v.assign(season=v.season.map(lambda s: (s // 10000 - 1) * 10001 + 1))
        pairs = v.merge(nxt, on=KEY, suffixes=("", "_next"))
        v["rho"] = float(np.corrcoef(pairs.factor, pairs.factor_next)[0, 1]) if len(pairs) >= 3 else float("nan")
        out.append(v.assign(stat=stat)[["venue_id", "season", "stat", "factor", "factor_shrunk", "n_games", "rho"]])
    return pd.concat(out, ignore_index=True)


def rink_adjust(panel: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    for stat in RINK_STATS:
        f = factors[factors.stat == stat].set_index(KEY)["factor_shrunk"]
        idx = pd.MultiIndex.from_frame(out[KEY])
        out[stat] = out[stat] / f.reindex(idx).fillna(1.0).to_numpy()
    return out
