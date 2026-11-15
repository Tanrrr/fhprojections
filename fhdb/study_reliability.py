"""Stabilization constants (K) and year-over-year persistence (ρ) for any stat, one estimator for every kind.

Noise is measured empirically from game-to-game residuals (cluster variance), so goals bunching within
games (overdispersion) counts as luck, not talent.
"""
import numpy as np
import pandas as pd

from fhdb.study_data import STATS, Stat

MIN_GP, MIN_STARTS = 10, 5
K_DISAGREE = 2.0
GROUP = ("player_id", "season")
STRENGTH = {"ev_points": "EV", "toi_ev_pg": "EV", "ppp": "PP", "toi_pp_pg": "PP", "pp_share": "PP", "shp": "SH",
            "toi_sh_pg": "SH", "sv_pct_5v5": "5v5", "xgf60": "EV", "xga60": "EV"}


def _groups(rows: pd.DataFrame, num: str, den: str, group) -> pd.DataFrame:
    d = rows[[*group, num, den]].dropna()
    g = d.groupby(list(group), sort=False)
    out = pd.DataFrame({"N": g[num].sum(), "D": g[den].sum(), "n": g[num].size()})
    out = out[(out.D > 0) & (out.n >= 2)]
    r = (out.N / out.D).rename("r")
    d = d.join(r, on=list(group), how="inner")
    ss = ((d[num] - d["r"] * d[den]) ** 2).groupby([d[c] for c in group]).sum()
    out["r"] = r
    out["v"] = ss.reindex(out.index) / out.D ** 2 * out.n / (out.n - 1)
    return out


def _split_half(rows: pd.DataFrame, num: str, den: str, group, keep: pd.Index) -> tuple[float, float]:
    order = "date" if "date" in rows.columns else "game_id"
    d = rows[[*group, order, num, den]].dropna().sort_values(order)
    d = d[d.set_index(list(group)).index.isin(keep)]
    d["half"] = d.groupby(list(group)).cumcount() % 2
    h = d.groupby([*group, "half"])[[num, den]].sum().unstack("half")
    ok = (h[(den, 0)] > 0) & (h[(den, 1)] > 0)
    h = h[ok]
    if len(h) < 3:
        return float("nan"), float("nan")
    r = np.corrcoef(h[(num, 0)] / h[(den, 0)], h[(num, 1)] / h[(den, 1)])[0, 1]
    full = 2 * r / (1 + r) if r > -1 else float("nan")
    return float(r), float(full)


def reliability(rows: pd.DataFrame, num: str, den: str, group=GROUP, kind: str = "rate") -> dict:
    g = _groups(rows, num, den, group)
    nan = float("nan")
    if len(g) < 3:
        return {"mean": nan, "talent_sd": nan, "K_mom": nan, "K_split": nan, "overdispersion": nan, "n": len(g)}
    w = g.D / g.D.sum()
    mu = g.N.sum() / g.D.sum()
    between = float((w * (g.r - mu) ** 2).sum())
    noise_mean = float((w * g.v).sum())
    sigma2 = between - noise_mean  # <= 0: no detectable talent spread, so no K from moments
    noise_per_unit = float((w * g.v * g.D).sum())
    ref = {"rate": mu, "prop": mu * (1 - mu)}.get(kind)
    _, full = _split_half(rows, num, den, group, g.index)
    k_split = float(_harmonic(g.D) * (1 - full) / full) if full > 0 else nan
    return {"mean": float(mu), "talent_sd": float(np.sqrt(max(sigma2, 0.0))),
            "K_mom": noise_per_unit / sigma2 if kind != "diff" and sigma2 > 0 else nan, "K_split": k_split,
            "overdispersion": noise_per_unit / ref if ref else nan, "n": len(g),
            "noise_per_unit": noise_per_unit}


def _harmonic(D) -> float:
    """Effective exposure for a correlation over mixed sample sizes: reliability ~ 1 / (1 + K * mean(1/D))."""
    D = np.asarray(D, dtype=float)
    return float(len(D) / (1 / D).sum())


def shrink(N, D, mu, K):
    return (np.asarray(N, dtype=float) + K * mu) / (np.asarray(D, dtype=float) + K)


def persistence(rows: pd.DataFrame, num: str, den: str, K: float, group=GROUP) -> dict:
    g = _groups(rows, num, den, group).reset_index()
    key = [c for c in group if c != "season"]
    g["year"] = g["season"] // 10000
    nxt = g.assign(year=g["year"] - 1)
    pairs = g.merge(nxt, on=[*key, "year"], suffixes=("_1", "_2"))
    if len(pairs) < 3 or not np.isfinite(K):
        return {"rho": float("nan"), "rho_raw": float("nan"), "n_pairs": len(pairs)}
    raw = float(np.corrcoef(pairs.r_1, pairs.r_2)[0, 1])
    # Method of moments on talent: noise is independent across seasons, so the weighted covariance of rates is
    # the talent covariance; each season's talent variance is between-variance minus mean noise (as for K).
    w = 2 / (1 / pairs.D_1 + 1 / pairs.D_2)
    w = w / w.sum()
    d1, d2 = pairs.r_1 - (w * pairs.r_1).sum(), pairs.r_2 - (w * pairs.r_2).sum()
    t1 = (w * d1 ** 2).sum() - (w * pairs.v_1).sum()
    t2 = (w * d2 ** 2).sum() - (w * pairs.v_2).sum()
    if t1 > 0 and t2 > 0:
        rho = float((w * d1 * d2).sum() / np.sqrt(t1 * t2))
    else:  # no talent spread by moments: fall back to disattenuating the raw correlation
        h1, h2 = _harmonic(pairs.D_1), _harmonic(pairs.D_2)
        rho = raw / float(np.sqrt(h1 / (h1 + K) * h2 / (h2 + K)))
    return {"rho": rho, "rho_raw": raw, "n_pairs": len(pairs)}


def stat_rows(panels: dict[str, pd.DataFrame], stat: Stat, position: str, seasons: list[int]) -> tuple[pd.DataFrame, tuple]:
    """The qualifying game rows for one stat/position, and the grouping key."""
    p = panels[stat.level]
    p = p[p["season"].isin(seasons)]
    if stat.level == "player":
        p = p[p["position_group"] == position]
        gp = p.groupby(list(GROUP))["games"].transform("sum")
        return p[gp >= MIN_GP], GROUP
    if stat.level == "goalie":
        starts = p.groupby(list(GROUP))["started"].transform("sum")
        p = p[starts >= MIN_STARTS]
        return (p if stat.name == "ga60" else p[p["started"]]), GROUP
    return p, ("team_id", "season")


def choose_k(k_mom: float, k_split: float) -> float:
    return k_mom if np.isfinite(k_mom) else k_split


def run_reliability(panels: dict[str, pd.DataFrame], seasons: list[int],
                    stats: tuple[Stat, ...] = STATS) -> tuple[pd.DataFrame, pd.DataFrame]:
    rel, pers = [], []
    for stat in stats:
        for pos in stat.positions:
            rows, group = stat_rows(panels, stat, pos, seasons)
            r = reliability(rows, stat.num, stat.den, group, stat.kind)
            K = choose_k(r["K_mom"], r["K_split"])
            ks = [k for k in (r["K_mom"], r["K_split"]) if np.isfinite(k) and k > 0]
            flag = "split only" if stat.kind == "diff" else "no talent signal" if not np.isfinite(r["K_mom"]) else (
                "K disagree" if len(ks) == 2 and max(ks) / min(ks) > K_DISAGREE else "")
            base = {"stat": stat.name, "position": pos, "strength": STRENGTH.get(stat.name, "all")}
            rel.append({**base, "kind": stat.kind, "unit": stat.unit, "mean": r["mean"], "talent_sd": r["talent_sd"],
                        "K": K, "K_mom": r["K_mom"], "K_split": r["K_split"], "overdispersion": r["overdispersion"],
                        "noise_per_unit": r.get("noise_per_unit", float("nan")), "n_player_seasons": r["n"],
                        "flag": flag})
            pr = persistence(rows, stat.num, stat.den, K, group)
            pers.append({**base, "rho": pr["rho"], "rho_raw": pr["rho_raw"], "n_pairs": pr["n_pairs"]})
    return pd.DataFrame(rel), pd.DataFrame(pers)
