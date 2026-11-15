"""Synthetic game-level data with known truth, for stability-study tests."""
import numpy as np
import pandas as pd
from scipy import stats


def _gamma_talent(z: np.ndarray, mean: float, sd: float) -> np.ndarray:
    shape, scale = (mean / sd) ** 2, sd ** 2 / mean
    return stats.gamma.ppf(stats.norm.cdf(z), shape, scale=scale)


def make_rate_panel(n_players=400, seasons=(20212022, 20222023), games: int | tuple = 82, mean=0.02, talent_sd=0.008,
                    dispersion=1.0, rho=0.8, seed=0, exposure_spread=0.0) -> pd.DataFrame:
    """Gamma talent per player (latent correlation `rho` season to season); Poisson (or NB) events over ~15 min/game."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_players)
    scale = rng.uniform(1 - exposure_spread, 1 + exposure_spread, n_players)  # per-player ice-time level
    rows = []
    per_season = games if isinstance(games, (list, tuple)) else [games] * len(seasons)
    for i, (season, games) in enumerate(zip(seasons, per_season)):
        if i:
            z = rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal(n_players)
        talent = _gamma_talent(z, mean, talent_sd)
        den = rng.uniform(12, 18, (n_players, games)) * scale[:, None]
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


def make_everything(seed: int = 0, n_seasons: int = 4):
    """A small synthetic league with every column the study reads: (panels, players, careers, completed)."""
    rng = np.random.default_rng(seed)
    teams = list(range(1, 17))
    starts = list(range(2020, 2020 + n_seasons))
    seasons = [y * 10000 + y + 1 for y in starts]
    skaters = [(t * 100 + i, t, "D" if i >= 9 else "F") for t in teams for i in range(13)]
    goalies = [(t * 100 + 50 + k, t) for t in teams for k in (0, 1)]
    talent = {p: rng.gamma(9, 1 / 9) for p, _, _ in skaters}
    born = {p: pd.Timestamp(f"{int(rng.integers(1986, 2003))}-06-01") for p, _, _ in skaters}
    prow, grow, trow = [], [], []
    gid = 0
    for season, start in zip(seasons, starts):
        for p in talent:
            talent[p] = 0.8 * talent[p] + 0.2 * rng.gamma(9, 1 / 9)
        for day in range(82):
            date = pd.Timestamp(f"{start}-10-10") + pd.Timedelta(days=2 * day)
            order = rng.permutation(teams)
            for h, a in zip(order[::2], order[1::2]):
                gid += 1
                gf = {h: int(rng.poisson(3)), a: int(rng.poisson(3))}
                for team, opp in ((h, a), (a, h)):
                    trow.append({"game_id": gid, "season": season, "date": date, "team_id": team, "opp_id": opp,
                                 "venue_id": h, "ev_min": 48.0, "xgf_ev": rng.gamma(4, 0.6), "xga_ev": rng.gamma(4, 0.6),
                                 "pp_min": 6.0, "gf": gf[team], "ga": gf[opp], "sa": int(rng.poisson(30)),
                                 "toi_min": 60.0, "games": 1})
                    goalie = team * 100 + (50 if rng.random() < 0.7 else 51)
                    ga, xga = gf[opp], rng.gamma(6, 0.5)
                    grow.append({"game_id": gid, "season": season, "date": date, "player_id": goalie, "team_id": team,
                                 "venue_id": h, "started": True, "toi_min": 60.0, "shots_against": 30,
                                 "saves": 30 - min(ga, 30), "ga": ga, "saves_5v5": 22, "sa_5v5": 24, "xga": xga,
                                 "unblocked_against": 45, "gsax": xga - ga, "win": int(gf[team] > gf[opp]),
                                 "shutout": int(ga == 0), "games": 1})
                    for pid, t, pos in skaters:
                        if t != team:
                            continue
                        m, toi = talent[pid], rng.uniform(13, 21) if pos == "D" else rng.uniform(10, 18)
                        pois = lambda r: int(rng.poisson(r * m * toi))  # noqa: E731
                        goals, a1, a2, sog = pois(0.012), pois(0.010), pois(0.008), pois(0.12)
                        hits = int(rng.poisson(0.05 * toi * (1.3 if h == teams[0] else 1.0)))
                        ppp, shp, fow, fol = pois(0.004), int(rng.poisson(0.0005 * toi)), pois(0.3 if pos == "F" else 0), int(rng.poisson(0.3 * toi)) if pos == "F" else 0
                        ixg = 0.09 * sog
                        gfo = goals + a1 + a2 + int(rng.poisson(0.03 * toi))
                        prow.append({"game_id": gid, "season": season, "date": date, "player_id": pid, "team_id": team,
                                     "opp_id": opp, "venue_id": h, "position_group": pos, "toi_min": toi,
                                     "toi_ev_min": 0.8 * toi, "toi_pp_min": 0.12 * toi * m, "toi_sh_min": 0.08 * toi,
                                     "goals": goals, "a1": a1, "a2": a2, "assists": a1 + a2, "points": goals + a1 + a2,
                                     "primary_points": goals + a1, "ev_points": max(goals + a1 + a2 - ppp - shp, 0),
                                     "ppp": ppp, "shp": shp, "sog": sog, "ixg": ixg, "goals_minus_ixg": goals - ixg,
                                     "hits": hits, "blocks": int(rng.poisson(0.04 * toi)), "pim": int(rng.poisson(0.03 * toi)),
                                     "takeaways": int(rng.poisson(0.02 * toi)), "giveaways": int(rng.poisson(0.03 * toi)),
                                     "fow": fow, "fol": fol, "fo": fow + fol, "plus_minus": int(rng.integers(-1, 2)),
                                     "onice_gf": gfo, "onice_sf": gfo + int(rng.poisson(0.5 * toi)),
                                     "team_pp_min": 6.0, "games": 1})
    players = pd.DataFrame(
        [{"player_id": p, "birth_date": born[p], "position": "C" if pos == "F" else "D",
          "draft_overall": int(rng.integers(1, 200)) if rng.random() < 0.8 else None} for p, _, pos in skaters]
        + [{"player_id": g, "birth_date": pd.Timestamp("1995-01-01"), "position": "G", "draft_overall": 40}
           for g, _ in goalies])
    careers = []
    for p, _, pos in skaters:
        y = born[p].year + 19
        x = rng.uniform(0.4, 1.6)
        careers += [{"player_id": p, "season": y * 10000 + y + 1, "league": "LX", "team": "T", "gp": 60, "goals": None,
                     "assists": None, "points": round(60 * x), "gaa": None, "sv_pct": None},
                    {"player_id": p, "season": (y + 1) * 10000 + y + 2, "league": "NHL", "team": "T", "gp": 70,
                     "goals": None, "assists": None, "points": round(70 * 0.4 * x), "gaa": None, "sv_pct": None}]
    panels = {"player": pd.DataFrame(prow), "goalie": pd.DataFrame(grow), "team": pd.DataFrame(trow)}
    return panels, players, pd.DataFrame(careers), seasons
