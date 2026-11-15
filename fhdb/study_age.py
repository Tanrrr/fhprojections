"""Age curves by the delta method on regressed season values, with a survivor-bias correction for dropouts."""
import numpy as np
import pandas as pd

from fhdb.study_data import AGE_CORRECTED, AGE_STATS, STAT_BY_NAME, Stat
from fhdb.study_reliability import GROUP, shrink, stat_rows

MIN_BIN = 20
REPLACEMENT_PCT = 10
AGE_BANDS = [0, 24, 28, 32, 99]  # ≤23, 24–27, 28–31, 32+


def age_on(season: int, birth_date) -> float:
    if birth_date is None or pd.isna(birth_date):
        return float("nan")
    ref = pd.Timestamp(year=season % 10000, month=2, day=1)
    return (ref - pd.Timestamp(birth_date)).days / 365.25


def season_values(panels: dict[str, pd.DataFrame], stat: Stat, rel_row: pd.Series, players: pd.DataFrame,
                  seasons: list[int] | None = None) -> pd.DataFrame:
    out = []
    for pos in stat.positions:
        p = panels[stat.level]
        rows, _ = stat_rows(panels, stat, pos, seasons or sorted(p["season"].unique()))
        g = rows.groupby(list(GROUP)).agg(N=(stat.num, "sum"), D=(stat.den, "sum")).reset_index()
        g = g[g.D > 0].assign(position=pos)
        g["value"] = shrink(g.N, g.D, rel_row["mean"], rel_row["K"])
        out.append(g)
    sv = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=[*GROUP, "N", "D", "position", "value"])
    born = players.set_index("player_id")["birth_date"]
    sv["age"] = [age_on(s, born.get(p)) for p, s in zip(sv.player_id, sv.season)]
    return sv.dropna(subset=["age"])


def _fit(age, delta, w) -> np.poly1d:
    return np.poly1d(np.polyfit(age, delta, 2, w=np.sqrt(w)))


def _curve_for(sv: pd.DataFrame, corrected: bool) -> pd.DataFrame:
    sv = sv.assign(year=sv.season // 10000, age_int=np.floor(sv.age).astype(int))
    nxt = sv[["player_id", "year", "value", "D"]].assign(year=lambda d: d.year - 1)
    pairs = sv.merge(nxt, on=["player_id", "year"], suffixes=("", "_2"))
    pairs["delta"] = pairs.value_2 - pairs.value
    pairs["w"] = 2 * pairs.D * pairs.D_2 / (pairs.D + pairs.D_2)
    if len(pairs) < 3 * MIN_BIN:
        return pd.DataFrame()
    unc = _fit(pairs.age_int, pairs.delta, pairs.w)
    n = pairs.groupby("age_int").size()
    ages = n[n >= MIN_BIN].index.to_numpy()
    fit = unc
    if corrected:
        last_year = sv.year.max()
        later = sv.groupby("player_id").year.transform("max")
        drop = sv[(sv.year == later) & (sv.year < last_year)].copy()
        band = pd.cut(sv.age, AGE_BANDS, right=False)
        repl = sv.groupby(band, observed=True).value.quantile(REPLACEMENT_PCT / 100)
        drop["repl"] = pd.cut(drop.age, AGE_BANDS, right=False).map(repl).astype(float)
        imputed = np.minimum(drop.value + unc(drop.age_int), drop.repl)
        both = pd.concat([pairs[["age_int", "delta", "w"]],
                          pd.DataFrame({"age_int": drop.age_int, "delta": imputed - drop.value, "w": drop.D / 2})])
        fit = _fit(both.age_int, both.delta, both.w)
    return pd.DataFrame({"age": ages, "delta": fit(ages), "delta_uncorrected": unc(ages), "n": n.loc[ages].to_numpy()})


def age_curves(panels: dict[str, pd.DataFrame], players: pd.DataFrame, rel: pd.DataFrame,
               stats: tuple[str, ...] = AGE_STATS) -> pd.DataFrame:
    out = []
    for name in stats:
        stat = STAT_BY_NAME[name]
        for pos in stat.positions:
            row = rel[(rel.stat == name) & (rel.position == pos)]
            if row.empty or not np.isfinite(row.iloc[0]["K"]):
                continue
            sv = season_values(panels, Stat(**{**stat.__dict__, "positions": (pos,)}), row.iloc[0], players)
            c = _curve_for(sv, name in AGE_CORRECTED)
            if not c.empty:
                out.append(c.assign(stat=name, position=pos))
    cols = ["stat", "position", "age", "delta", "delta_uncorrected", "n"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)
