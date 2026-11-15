"""Shooter finishing and goalie saving on top of xG: ridge-penalised logistic with logit(xg_cal) as offset.

The L2 penalty shrinks each skill toward 0 (league average) in proportion to sample size, which is
equivalent to random effects; λ is chosen on a held-out season.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

LAMBDAS = (3, 10, 30, 100, 300, 1000)
HALF_LIFE_SEASONS = 1.0
EPS = 1e-6


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _fit_rows(df: pd.DataFrame) -> pd.Series:
    return df["goalie_id"].notna() & (df["empty_net"] != True)  # noqa: E712


def decay_weights(seasons: pd.Series, latest: int) -> np.ndarray:
    return 0.5 ** ((latest // 10000 - seasons.to_numpy() // 10000) / HALF_LIFE_SEASONS)


def fit_skills(df: pd.DataFrame, lam_shooter: float, lam_goalie: float,
               weights: np.ndarray | None = None) -> tuple[dict[int, float], dict[int, float]]:
    m = _fit_rows(df).to_numpy()
    d = df[m]
    w = np.ones(len(d)) if weights is None else np.asarray(weights, dtype=float)[m]
    s_ids, s_idx = np.unique(d["shooter_id"].to_numpy(), return_inverse=True)
    g_ids, g_idx = np.unique(d["goalie_id"].to_numpy().astype(np.int64), return_inverse=True)
    off, y = _logit(d["xg_cal"]), d["is_goal"].to_numpy(dtype=float)
    ns = len(s_ids)

    def loss(theta):
        b, c = theta[:ns], theta[ns:]
        p = np.clip(_sigmoid(off + b[s_idx] + c[g_idx]), EPS, 1 - EPS)
        ll = -(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum()
        r = w * (p - y)
        grad = np.concatenate([np.bincount(s_idx, r, ns) + lam_shooter * b,
                               np.bincount(g_idx, r, len(g_ids)) + lam_goalie * c])
        return ll + lam_shooter / 2 * (b @ b) + lam_goalie / 2 * (c @ c), grad

    theta = minimize(loss, np.zeros(ns + len(g_ids)), jac=True, method="L-BFGS-B").x
    return dict(zip(s_ids.tolist(), theta[:ns])), dict(zip(g_ids.tolist(), theta[ns:]))


def _predict(df: pd.DataFrame, shooters: dict, goalies: dict) -> np.ndarray:
    b = df["shooter_id"].map(shooters).fillna(0).to_numpy()
    c = df["goalie_id"].map(goalies).fillna(0).to_numpy()
    return _sigmoid(_logit(df["xg_cal"]) + b + c)


def choose_lambdas(df: pd.DataFrame, completed: list[int]) -> tuple[float, float]:
    held = max(completed)
    train, test = df[df["season"] < held], df[(df["season"] == held) & _fit_rows(df)]
    w = decay_weights(train["season"], int(train["season"].max()))
    y = test["is_goal"].to_numpy(dtype=float)
    best = None
    for ls in LAMBDAS:
        for lg in LAMBDAS:
            p = np.clip(_predict(test, *fit_skills(train, ls, lg, w)), EPS, 1 - EPS)
            ll = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
            if best is None or ll < best[0]:
                best = (ll, ls, lg)
    return float(best[1]), float(best[2])


def _summaries(d: pd.DataFrame, shooters: dict, goalies: dict, window: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = _logit(d["xg_cal"])
    d = d.assign(b=d["shooter_id"].map(shooters).fillna(0), c=d["goalie_id"].map(goalies).fillna(0))
    d = d.assign(gax=_sigmoid(base + d["b"]) - d["xg_cal"], gsax=d["xg_cal"] - _sigmoid(base + d["c"]),
                 goal=d["is_goal"].astype(int))
    s = d.groupby("shooter_id").agg(n_shots=("goal", "size"), goals=("goal", "sum"), sum_xg=("xg_cal", "sum"),
                                     beta=("b", "first"), gax=("gax", "sum")).reset_index()
    g = d.groupby("goalie_id").agg(n_shots=("goal", "size"), ga=("goal", "sum"), sum_xg=("xg_cal", "sum"),
                                    gamma=("c", "first"), gsax=("gsax", "sum")).reset_index()
    s = s.rename(columns={"shooter_id": "player_id"}).assign(window=window)
    g = g.rename(columns={"goalie_id": "player_id"}).assign(window=window)
    g["player_id"] = g["player_id"].astype(np.int64)
    return s, g


def skill_tables(df: pd.DataFrame, lam_s: float, lam_g: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    fit = df[_fit_rows(df)]
    shooter_parts, goalie_parts = [], []
    for season in sorted(fit["season"].unique()):
        d = fit[fit["season"] == season]
        s, g = _summaries(d, *fit_skills(d, lam_s, lam_g), str(season))
        shooter_parts.append(s)
        goalie_parts.append(g)
    w = decay_weights(df["season"], int(df["season"].max()))
    pooled = fit_skills(df, lam_s, lam_g, w)
    s, g = _summaries(fit, *pooled, "pooled")
    shooter_parts.append(s)
    goalie_parts.append(g)
    adj = df["xg_cal"].astype(float).copy()
    m = _fit_rows(df)
    adj[m] = _predict(df[m], *pooled)
    return pd.concat(shooter_parts, ignore_index=True), pd.concat(goalie_parts, ignore_index=True), adj
