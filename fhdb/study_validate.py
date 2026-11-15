"""Rest-of-season validation, leave-one-season-out: does the shrunk estimate beat raw and last-season numbers?"""
import numpy as np
import pandas as pd

from fhdb.study_age import age_curves, age_on
from fhdb.study_data import AGE_STATS, STATS, Stat
from fhdb.study_reliability import GROUP, run_reliability, shrink, stat_rows

SKATER_CUTS = (10, 20, 30, 41, 60)
GOALIE_CUTS = (5, 10, 20, 30)
REMAIN = {"skater": 20, "goalie": 10}
PP_MOVE = 0.20
METHODS = ("raw", "last_season", "shrunk")


def fit_constants(panels, players, seasons: list[int], stats: tuple[Stat, ...] = STATS):
    sub = {k: v[v["season"].isin(seasons)] if "season" in v else v for k, v in panels.items()}
    rel, pers = run_reliability(sub, seasons, stats)
    age = age_curves(sub, players, rel, tuple(s.name for s in stats if s.name in AGE_STATS))
    return rel, pers, age


def _prior_seasons(panels, stat, pos, season, rel_row) -> pd.DataFrame:
    """Most recent earlier qualifying season per player: shrunk value and exposure."""
    earlier = sorted(s for s in panels[stat.level]["season"].unique() if s < season)
    if not earlier:
        return pd.DataFrame(columns=["player_id", "prev_value", "D_prev", "prev_season"])
    rows, _ = stat_rows(panels, stat, pos, earlier)
    g = rows.groupby(list(GROUP)).agg(N=(stat.num, "sum"), D=(stat.den, "sum")).reset_index()
    g = g[g.D > 0].sort_values("season").groupby("player_id").tail(1)
    g["prev_value"] = shrink(g.N, g.D, rel_row["mean"], rel_row["K"])
    return g.rename(columns={"D": "D_prev", "season": "prev_season"})[["player_id", "prev_value", "D_prev", "prev_season"]]


def _cut_split(rows: pd.DataFrame, stat: Stat, cut: int, remain: int) -> pd.DataFrame:
    rows = rows.sort_values("date")
    idx = rows.groupby("player_id").cumcount()
    total = rows.groupby("player_id")["player_id"].transform("size")
    rows = rows[total >= cut + remain]
    first = idx.loc[rows.index] < cut
    agg = lambda d: d.groupby("player_id")[[stat.num, stat.den]].sum()  # noqa: E731
    f, r = agg(rows[first]), agg(rows[~first])
    out = f.join(r.add_suffix("_r"))
    out.columns = ["N_c", "D_c", "N_r", "D_r"]
    return out[(out.D_c > 0) & (out.D_r > 0)].reset_index()


def _predict(split, prior, rel_row, rho, age_delta, players, season) -> pd.DataFrame:
    mu, K = rel_row["mean"], rel_row["K"]
    sigma2 = max(float(rel_row["talent_sd"]) ** 2, 1e-12)
    npu = K * sigma2
    d = split.merge(prior, on="player_id", how="left")
    has = d.prev_value.notna()
    # rho unknown (no consecutive seasons in the fit) -> 0: shrink toward the league mean, ignore last season
    rho = float(np.clip(rho if np.isfinite(rho) else 0.0, 0.0, 1.0))
    born = players.set_index("player_id")["birth_date"] if len(players) else pd.Series(dtype=object)
    ages = [np.floor(age_on(int(ps), born.get(p))) if h else np.nan
            for p, ps, h in zip(d.player_id, d.prev_season.fillna(0), has)]
    adelta = np.array([age_delta.get(a, 0.0) if np.isfinite(a) else 0.0 for a in ages])
    last = np.where(has, d.prev_value, mu)
    prior_mean = np.where(has, mu + rho * (d.prev_value - mu) + adelta, mu)
    rel_prev = np.where(has, d.D_prev / (d.D_prev + K), 0.0)
    var_prior = np.maximum(sigma2 * (1 - rho ** 2 * rel_prev), 1e-12)
    d["raw"] = d.N_c / d.D_c
    d["last_season"] = last
    d["shrunk"] = shrink(d.N_c, d.D_c, prior_mean, npu / var_prior)
    d["target"] = d.N_r / d.D_r
    return d


def validate(panels, players, completed: list[int], stats: tuple[Stat, ...] = STATS):
    errs, skipped, moves = [], [], []
    for target in completed[1:]:
        rel, pers, age = fit_constants(panels, players, [s for s in completed if s != target], stats)
        for stat in stats:
            if stat.level == "team":  # team context: reliability/persistence only (spec goal 3 is players + goalies)
                continue
            cuts, remain = (GOALIE_CUTS, REMAIN["goalie"]) if stat.level == "goalie" else (SKATER_CUTS, REMAIN["skater"])
            for pos in stat.positions:
                key = (rel.stat == stat.name) & (rel.position == pos)
                if not key.any() or not np.isfinite(rel[key].iloc[0]["K"]):
                    continue
                rel_row = rel[key].iloc[0]
                prow = pers[(pers.stat == stat.name) & (pers.position == pos)]
                rho = float(prow.iloc[0]["rho"]) if len(prow) else float("nan")
                arow = age[(age.stat == stat.name) & (age.position == pos)] if len(age) else age
                age_delta = dict(zip(arow.age, arow.delta)) if len(arow) else {}
                rows, _ = stat_rows(panels, stat, pos, [target])
                prior = _prior_seasons(panels, stat, pos, target, rel_row)
                for cut in cuts:
                    split = _cut_split(rows, stat, cut, remain)
                    if split.empty:
                        skipped.append({"season": target, "position": pos, "cut": cut, "reason": "too few games"})
                        continue
                    d = _predict(split, prior, rel_row, rho, age_delta, players, target)
                    for m in METHODS:
                        errs.append(pd.DataFrame({"stat": stat.name, "position": pos, "cut": cut, "method": m,
                                                  "err": d[m] - d.target, "w": d.D_r}))
                    if stat.name == "pp_share":
                        mv = d[(d.target - d.raw).abs() > PP_MOVE]
                        moves.append(pd.DataFrame({"season": target, "player_id": mv.player_id, "cut": cut,
                                                   "first_share": mv.raw, "rest_share": mv.target}))
    cols = ["stat", "position", "cut", "method", "rmse", "mae", "n"]
    if errs:
        e = pd.concat(errs, ignore_index=True)
        e["w2"], e["wa"] = e.w * e.err ** 2, e.w * e.err.abs()
        g = e.groupby(["stat", "position", "cut", "method"])
        val = pd.DataFrame({"rmse": np.sqrt(g.w2.sum() / g.w.sum()), "mae": g.wa.sum() / g.w.sum(),
                            "n": g.size()}).reset_index()[cols]
    else:
        val = pd.DataFrame(columns=cols)
    skip = pd.DataFrame(skipped, columns=["season", "position", "cut", "reason"]).drop_duplicates()
    mv = pd.concat(moves, ignore_index=True) if moves else pd.DataFrame(
        columns=["season", "player_id", "cut", "first_share", "rest_share"])
    return val, skip, mv
