"""Leave-one-season-out LightGBM xG, season-drift calibration and flurry discounting."""
import json
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from fhdb.cli import current_season
from fhdb.fetch import REFETCH_DAYS
from fhdb.xg_features import CATEGORICAL, FEATURES

PARAM_GRID = [{"num_leaves": n, "min_data_in_leaf": m, "learning_rate": 0.05} for n in (15, 31, 63) for m in (50, 200)]
FIXED = {"objective": "binary", "verbosity": -1, "seed": 0}
MAX_ROUNDS, EARLY_STOP = 2000, 50
FLURRY_S = 3
CUP_WINS = 16  # 4 best-of-7 rounds
EPS = 1e-6


class XgError(Exception):
    pass


def completed_seasons(games: pd.DataFrame, today: date) -> list[int]:
    cutoff = pd.Timestamp(today - timedelta(days=REFETCH_DAYS))
    cur = current_season(today)
    out = []
    for season, g in games.groupby("season"):
        if season < cur and _cup_decided(g) and pd.Timestamp(g["date"].max()) <= cutoff:
            out.append(int(season))
    return sorted(out)


def _cup_decided(g: pd.DataFrame) -> bool:
    """A partly downloaded season (backfill fetches playoffs last) must not count: the champion has 16 playoff wins."""
    po = g[g["game_type"] == 3]
    if po.empty:
        return False
    winners = np.where(po["home_score"] > po["away_score"], po["home_id"], po["away_id"])
    return int(pd.Series(winners).value_counts().max()) >= CUP_WINS


def _split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Early-stopping split: latest training season, or 10% of games when only one season."""
    seasons = sorted(train["season"].unique())
    if len(seasons) > 1:
        return train[train["season"] != seasons[-1]], train[train["season"] == seasons[-1]]
    games = train["game_id"].unique()
    held = set(np.random.default_rng(0).choice(games, size=max(1, len(games) // 10), replace=False))
    mask = train["game_id"].isin(held)
    return train[~mask], train[mask]


def _fit(train: pd.DataFrame, params: dict) -> lgb.Booster:
    fit, val = _split(train)
    ds = lgb.Dataset(fit[FEATURES], fit["is_goal"].astype(int), categorical_feature=CATEGORICAL)
    dv = lgb.Dataset(val[FEATURES], val["is_goal"].astype(int), categorical_feature=CATEGORICAL, reference=ds)
    return lgb.train({**FIXED, **params}, ds, MAX_ROUNDS, valid_sets=[dv], valid_names=["valid"],
                     callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])


def _choose_params(train: pd.DataFrame) -> dict:
    # ponytail: grid picked once on the first fold and reused; per-fold refit if folds diverge in size a lot
    scored = [(_fit(train, p).best_score["valid"]["binary_logloss"], i) for i, p in enumerate(PARAM_GRID)]
    return PARAM_GRID[min(scored)[1]]


def score_loso(feat: pd.DataFrame, completed: list[int], model_dir: Path) -> tuple[pd.DataFrame, dict[int, list[int]]]:
    if len(completed) < 2:
        raise XgError(f"need 2 completed seasons, have {len(completed)}")
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    in_completed = feat["season"].isin(completed)
    params = _choose_params(feat[in_completed & (feat["season"] != completed[0])])
    xg = pd.Series(np.nan, index=feat.index)
    fold = pd.Series(0, index=feat.index)
    folds: dict[int, list[int]] = {}
    jobs = [(s, [c for c in completed if c != s], feat["season"] == s) for s in completed]
    jobs.append((0, list(completed), ~in_completed))
    for label, train_seasons, target in jobs:
        if not target.any():
            continue
        booster = _fit(feat[feat["season"].isin(train_seasons)], params)
        booster.save_model(str(model_dir / f"fold_{label}.txt"), num_iteration=booster.best_iteration)
        xg[target] = booster.predict(feat.loc[target, FEATURES], num_iteration=booster.best_iteration)
        fold[target] = label
        for s in feat.loc[target, "season"].unique():
            folds[int(s)] = train_seasons
    (model_dir / "features.json").write_text(json.dumps({"features": FEATURES, "categorical": CATEGORICAL,
                                                         "params": {**FIXED, **params}}, indent=2))
    scores = feat[["game_id", "event_id", "season"]].assign(xg=xg, fold=fold)
    return scores, folds


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _shifted(xg: np.ndarray, d: float) -> np.ndarray:
    return 1 / (1 + np.exp(-(_logit(xg) + d)))


def drift_shift(xg: np.ndarray, goals: float) -> float:
    xg = np.asarray(xg, dtype=float)
    return float(brentq(lambda d: _shifted(xg, d).sum() - goals, -3, 3))


def calibrate(scores: pd.DataFrame, is_goal: pd.Series, completed: list[int]) -> pd.Series:
    """xg_cal: each season shifted by the drift the nearest earlier completed season showed out of sample."""
    shift = {}
    for c in completed:
        m = scores["season"] == c
        shift[c] = drift_shift(scores.loc[m, "xg"].to_numpy(), float(is_goal[m].sum()))
    out = pd.Series(np.nan, index=scores.index)
    for season in scores["season"].unique():
        earlier = [c for c in completed if c < season]
        d = shift[earlier[-1]] if earlier else 0.0
        m = scores["season"] == season
        out[m] = _shifted(scores.loc[m, "xg"].to_numpy(), d)
    return out


def season_shifts(scores: pd.DataFrame, is_goal: pd.Series, completed: list[int]) -> dict[int, float]:
    """The shift applied to each season by `calibrate` (for the drift table)."""
    out = {}
    for season in scores["season"].unique():
        earlier = [c for c in completed if c < season]
        if not earlier:
            out[int(season)] = 0.0
            continue
        m = scores["season"] == earlier[-1]
        out[int(season)] = drift_shift(scores.loc[m, "xg"].to_numpy(), float(is_goal[m].sum()))
    return out


def flurry(df: pd.DataFrame, col: str = "xg_cal") -> pd.Series:
    """Within a same-team chain of shots each <= 3 s apart, xg_n * prod(1 - xg_k) over earlier shots in the chain."""
    order = df.sort_values(["game_id", "period", "game_seconds"], kind="stable").index
    g, p, team = (df.loc[order, c].to_numpy() for c in ("game_id", "period", "shooter_team_id"))
    t, x = df.loc[order, "game_seconds"].to_numpy(dtype=float), df.loc[order, col].to_numpy(dtype=float)
    out = np.empty(len(order))
    survive = 1.0
    for i in range(len(order)):
        chained = i > 0 and g[i] == g[i - 1] and p[i] == p[i - 1] and team[i] == team[i - 1] and t[i] - t[i - 1] <= FLURRY_S
        survive = survive if chained else 1.0
        out[i] = x[i] * survive
        survive *= 1 - x[i]
    return pd.Series(out, index=order).reindex(df.index)
