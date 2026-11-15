"""NHL equivalency (NHLe) factors per league, and whether pedigree predicts improvement beyond the age curve."""
import numpy as np
import pandas as pd

from fhdb.study_age import age_on, season_values
from fhdb.study_data import STAT_BY_NAME, Stat

MIN_GP, MAX_AGE, MIN_TRANSITIONS = 20, 25, 30
MAIN_FROM = 20102011
PEAK_MAX_AGE, BREAKOUT_MAX_AGE, MIN_CELL = 20, 24, 30
UNDRAFTED = 300
BANDS = [(1, 10, "1-10"), (11, 32, "11-32"), (33, 96, "33-96")]
BREAKOUT_STATS = ("points_pg", "points")


def _pos(position) -> str | None:
    return None if position == "G" else ("D" if position == "D" else "F")


def _seasons(careers: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    c = careers.dropna(subset=["gp", "points", "league", "season"])
    c = c.groupby(["player_id", "season", "league"], as_index=False)[["gp", "points"]].sum()
    p = players.set_index("player_id")
    c["position"] = c.player_id.map(p["position"]).map(_pos)
    c["age"] = [age_on(int(s), p["birth_date"].get(pid)) for pid, s in zip(c.player_id, c.season)]
    return c.dropna(subset=["position"])


def _transitions(c: pd.DataFrame, src: str, dst: str) -> pd.DataFrame:
    a = c[(c.league == src) & (c.gp >= MIN_GP) & (c.age <= MAX_AGE)]
    b = c[(c.league == dst) & (c.gp >= MIN_GP)].assign(season=lambda d: (d.season // 10000 - 1) * 10001 + 1)
    return a.merge(b, on=["player_id", "season", "position"], suffixes=("_a", "_b"))


def _ratio(t: pd.DataFrame) -> float:
    return (t.points_b.sum() / t.gp_b.sum()) / (t.points_a.sum() / t.gp_a.sum()) if len(t) and t.points_a.sum() else np.nan


def _boot(t: pd.DataFrame, n_boot: int, rng) -> tuple[float, float]:
    if len(t) < 3:
        return np.nan, np.nan
    ids = t.player_id.unique()
    by = {k: g for k, g in t.groupby("player_id")}
    vals = [_ratio(pd.concat([by[i] for i in rng.choice(ids, len(ids))])) for _ in range(n_boot)]
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def league_equivalency(careers: pd.DataFrame, players: pd.DataFrame, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = _seasons(careers, players)
    out = []
    for pos in sorted(c.position.unique()):
        cp = c[c.position == pos]
        leagues = sorted(set(cp.league) - {"NHL"})
        direct = {}
        for lg in leagues:
            t_all = _transitions(cp, lg, "NHL")
            t = t_all[t_all.season + 10001 >= MAIN_FROM]  # the NHL season is s + 1
            direct[lg] = (t, _ratio(t_all))
        rows = {}
        for lg, (t, incl) in direct.items():
            if len(t) >= MIN_TRANSITIONS:
                lo, hi = _boot(t, n_boot, rng)
                rows[lg] = {"factor": _ratio(t), "lo": lo, "hi": hi, "n_transitions": len(t), "via": "direct"}
            rows.setdefault(lg, {"factor": np.nan, "lo": np.nan, "hi": np.nan, "n_transitions": len(t), "via": "none"})
            rows[lg]["factor_incl_pre2010"] = incl
        for lg in leagues:
            if rows[lg]["via"] == "direct":
                continue
            cands = [(len(tm), m, tm) for m in leagues if m != lg and rows[m]["via"] == "direct"
                     for tm in [_transitions(cp, lg, m)]]
            cands = [x for x in cands if x[0] >= MIN_TRANSITIONS]
            if cands:
                n, m, tm = max(cands, key=lambda x: x[0])
                lo, hi = _boot(tm, n_boot, rng)
                f = rows[m]
                rows[lg].update(factor=_ratio(tm) * f["factor"], lo=lo * f["lo"], hi=hi * f["hi"], via=m)
        out += [{"league": lg, "position": pos, **r} for lg, r in rows.items()]
    cols = ["league", "position", "factor", "lo", "hi", "n_transitions", "via", "factor_incl_pre2010"]
    return pd.DataFrame(out, columns=cols)


def nhle_peak(careers: pd.DataFrame, players: pd.DataFrame, equiv: pd.DataFrame) -> pd.Series:
    c = _seasons(careers, players)
    c = c[(c.league != "NHL") & (c.gp >= MIN_GP) & (c.age <= PEAK_MAX_AGE)]
    f = equiv.set_index(["league", "position"])["factor"]
    c["nhle"] = c.points / c.gp * [f.get((lg, p), np.nan) for lg, p in zip(c.league, c.position)]
    return c.groupby("player_id").nhle.max()


def _band(pick) -> str:
    if pick is None or pd.isna(pick):
        return "97+"
    for lo, hi, label in BANDS:
        if lo <= pick <= hi:
            return label
    return "97+"


def _residuals(panel, players, age, rel_row, stat: Stat, pos: str) -> pd.DataFrame:
    sv = season_values({"player": panel}, Stat(**{**stat.__dict__, "positions": (pos,)}), rel_row, players)
    sv = sv.assign(year=sv.season // 10000, age_int=np.floor(sv.age).astype(int))
    nxt = sv[["player_id", "year", "value"]].assign(year=lambda d: d.year - 1)
    pr = sv.merge(nxt, on=["player_id", "year"], suffixes=("", "_2"))
    pr = pr[pr.age_int <= BREAKOUT_MAX_AGE]
    arow = age[(age.stat == stat.name) & (age.position == pos)] if len(age) else age
    delta = dict(zip(arow.age, arow.delta)) if len(arow) else {}
    pr["residual"] = pr.value_2 - pr.value - pr.age_int.map(lambda a: delta.get(a, 0.0))
    return pr


def _merge_terciles(g: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """Terciles with < MIN_CELL rows merge into their neighbour (spec); a short last group joins the one before."""
    groups: list[list[str]] = []
    for t in ("low", "mid", "high"):
        if not (g.tercile == t).any():
            continue
        if groups and (g.tercile.isin(groups[-1]).sum() < MIN_CELL):
            groups[-1].append(t)
        else:
            groups.append([t])
    if len(groups) > 1 and g.tercile.isin(groups[-1]).sum() < MIN_CELL:
        last = groups.pop()
        groups[-1] += last
    cells = [("+".join(ts), g[g.tercile.isin(ts)]) for ts in groups]
    return [(label, h) for label, h in cells if len(h) >= MIN_CELL]  # whole (band, age) under the minimum: no cell


def _cells(d: pd.DataFrame, rng, n_boot: int) -> list[dict]:
    out = []
    for (band, a), g in d.groupby(["band", "age_int"]):
        for terc, h in _merge_terciles(g):
            boots = [h.residual.to_numpy()[rng.integers(0, len(h), len(h))].mean() for _ in range(n_boot)]
            out.append({"tier": f"{band}|{terc}", "age": int(a), "extra_delta": float(h.residual.mean()),
                        "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)), "n": len(h)})
    return out


def _ols(d: pd.DataFrame) -> list[dict]:
    X = np.column_stack([np.ones(len(d)), d.nhle.fillna(0), d.nhle.notna().astype(float), np.log(d.draft), d.value])
    beta, *_ = np.linalg.lstsq(X, d.residual, rcond=None)
    resid = d.residual - X @ beta
    s2 = (resid ** 2).sum() / max(len(d) - X.shape[1], 1)
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
    return [{"term": t, "coef": float(b), "se": float(s)}
            for t, b, s in zip(["intercept", "nhle_peak", "has_nhle", "log_draft", "current_value"], beta, se)]


def breakout(panel, careers, players, equiv, age, rel, n_boot: int = 500, seed: int = 0):
    rng = np.random.default_rng(seed)
    peak = nhle_peak(careers, players, equiv)
    draft = players.set_index("player_id")["draft_overall"]
    effects, model = [], []
    for name in BREAKOUT_STATS:
        stat = STAT_BY_NAME[name]
        parts = []
        for pos in stat.positions:
            row = rel[(rel.stat == name) & (rel.position == pos)]
            if row.empty or not np.isfinite(row.iloc[0]["K"]):
                continue
            parts.append(_residuals(panel, players, age, row.iloc[0], stat, pos))
        if not parts:
            continue
        d = pd.concat(parts, ignore_index=True)
        d["nhle"] = d.player_id.map(peak)
        d["draft"] = d.player_id.map(draft).fillna(UNDRAFTED).clip(lower=1)
        d["band"] = d.player_id.map(draft).map(_band)
        q = d.nhle.quantile([1 / 3, 2 / 3]).to_numpy()
        d["tercile"] = np.select([d.nhle.isna() | (d.nhle <= q[0]), d.nhle <= q[1]], ["low", "mid"], "high")
        effects += [{"stat": name, **c} for c in _cells(d, rng, n_boot)]
        model += [{"stat": name, **m} for m in _ols(d)]
    eff_cols = ["stat", "tier", "age", "extra_delta", "lo", "hi", "n"]
    return pd.DataFrame(effects, columns=eff_cols), pd.DataFrame(model, columns=["stat", "term", "coef", "se"])
