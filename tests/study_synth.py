"""Synthetic game-level data with known truth, for stability-study tests."""
import numpy as np
import pandas as pd
from scipy import stats


def _gamma_talent(z: np.ndarray, mean: float, sd: float) -> np.ndarray:
    shape, scale = (mean / sd) ** 2, sd ** 2 / mean
    return stats.gamma.ppf(stats.norm.cdf(z), shape, scale=scale)


def make_rate_panel(n_players=400, seasons=(20212022, 20222023), games: int | tuple = 82, mean=0.02, talent_sd=0.008,
                    dispersion=1.0, rho=0.8, seed=0) -> pd.DataFrame:
    """Gamma talent per player (latent correlation `rho` season to season); Poisson (or NB) events over ~15 min/game."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_players)
    rows = []
    per_season = games if isinstance(games, (list, tuple)) else [games] * len(seasons)
    for i, (season, games) in enumerate(zip(seasons, per_season)):
        if i:
            z = rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal(n_players)
        talent = _gamma_talent(z, mean, talent_sd)
        den = rng.uniform(12, 18, (n_players, games))
        lam = talent[:, None] * den
        if dispersion == 1.0:
            num = rng.poisson(lam)
        else:
            n = lam / (dispersion - 1)
            num = rng.negative_binomial(n, n / (n + lam))
        start = pd.Timestamp(f"{season // 10000}-10-10")
        for p in range(n_players):
            for g in range(games):
                rows.append((p, season, season * 1000 + g, start + pd.Timedelta(days=2 * g), num[p, g], den[p, g]))
    return pd.DataFrame(rows, columns=["player_id", "season", "game_id", "date", "num", "den"])
