"""Monte Carlo rest-of-season simulation: talent drawn once per run, every remaining game played out."""
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from fhdb.proj_config import GOALIE_CATS, SKATER_CATS, Override
from fhdb.proj_inputs import (availability, env_ratio, goalie_inputs, skater_role, skater_talent, team_context)

RINK_COLS = {"hits": "HIT", "blocks": "BLK", "takeaways": "TK", "giveaways": "GV"}
MIN_VAR = 1e-15
OUT_MIN_GAMES = 3  # fewer straight team games missed is usually rest or day-to-day, not an absence spell


@dataclass
class ProjectionInputs:
    skaters: pd.DataFrame
    goalies: pd.DataFrame
    teams: pd.DataFrame
    games: pd.DataFrame
    rink: pd.DataFrame
    spell_lengths: np.ndarray
    pp_move: tuple
    b2b_factor: float
    overrides: list = field(default_factory=list)
    var_multiplier: dict = field(default_factory=lambda: {"F": 1.0, "D": 1.0, "G": 1.0})
    goalie_swap_p: float = 0.0  # chance per simulated season that the starter loses the job (step 3 finding)


def build_inputs(panels, players, careers, constants, schedule, rosters, as_of: date, season: int,
                 end_date: date | None, overrides: list[Override], shooter_skill=None,
                 var_multiplier: dict | None = None) -> ProjectionInputs:
    talent = skater_talent(panels["player"], players, careers, constants, as_of, season, rosters, shooter_skill)
    role, pp_move = skater_role(panels["player"], constants, as_of, season, rosters)
    avail, lengths = availability(panels["player"], schedule, as_of, season)
    teams = team_context(panels["team"], constants, as_of, season)
    skaters = talent.merge(role.drop(columns="position_group"), on="player_id", how="inner")
    skaters = skaters.merge(avail, on="player_id", how="left")
    skaters["p_spell"] = skaters.p_spell.fillna(avail.p_spell.median() if len(avail) else 0.0)
    skaters["out_now"] = skaters.out_now.fillna(0).astype(int)
    # a rostered player with an NHL history but no games this season (e.g. injured since opening night) is out
    # for every team game so far; a call-up with no history is not
    pl = panels["player"]
    before = pl[pd.to_datetime(pl["date"]) < pd.Timestamp(as_of)]
    cur = before[before.season == season]
    team_games = cur.drop_duplicates(["game_id", "team_id"]).groupby("team_id").size()
    idle = ~skaters.player_id.isin(set(cur.player_id)) & skaters.player_id.isin(set(before[before.season < season].player_id))
    skaters.loc[idle, "out_now"] = skaters.loc[idle, "team_id"].map(team_games).fillna(0).astype(int)
    skaters["env_ratio"] = skaters.player_id.map(env_ratio(panels["player"], teams, role)).fillna(1.0)
    goalies, b2b = goalie_inputs(panels["goalie"], rosters, constants, as_of, season)
    sched = schedule[(schedule.season == season) & (schedule.game_type == 2)].copy()
    sched["date"] = pd.to_datetime(sched.date).dt.date
    sched = sched[(sched.date >= as_of) & ((sched.date <= end_date) if end_date else True)]
    rink = constants.rink
    if len(rink):
        rink = rink.sort_values("season").groupby(["venue_id", "stat"], as_index=False).last()[["venue_id", "stat", "factor_shrunk"]]
    gf = constants.goalie_findings
    lost = gf[(gf.finding == "starter_lost_job") & (gf.cut == 20)].value if len(gf) else pd.Series(dtype=float)
    swap_p = float(lost.iloc[0]) if len(lost) and np.isfinite(lost.iloc[0]) else 0.0
    return ProjectionInputs(skaters.reset_index(drop=True), goalies, teams, sched.sort_values("date").reset_index(drop=True),
                            rink, lengths if len(lengths) else np.array([1]), pp_move, b2b, overrides,
                            var_multiplier or {"F": 1.0, "D": 1.0, "G": 1.0}, swap_p)


def _gamma(rng, m: float, v: float, n: int) -> np.ndarray:
    if m <= 0 or not np.isfinite(m):
        return np.zeros(n)
    if v <= MIN_VAR or not np.isfinite(v):
        return np.full(n, m)
    return rng.gamma(m * m / v, v / m, n)


def _beta(rng, m: float, v: float, n: int) -> np.ndarray:
    m = float(np.clip(m, 1e-6, 1 - 1e-6))
    v = min(v, 0.99 * m * (1 - m))
    if v <= MIN_VAR or not np.isfinite(v):
        return np.full(n, m)
    k = m * (1 - m) / v - 1
    return rng.beta(m * k, (1 - m) * k, n)


class _TeamGames:
    """Per team: its remaining games (in date order) with opponent, venue, back-to-back flag, and env draws."""

    def __init__(self, inp: ProjectionInputs, n_sims: int, seed: int):
        g = inp.games
        self.by_team: dict[int, pd.DataFrame] = {}
        for tid in set(g.home_id) | set(g.away_id):
            mine = g[(g.home_id == tid) | (g.away_id == tid)].sort_values("date").reset_index(drop=True)
            mine["opp"] = np.where(mine.home_id == tid, mine.away_id, mine.home_id)
            d = pd.to_datetime(mine.date)
            mine["b2b"] = d.diff().dt.days.eq(1)
            self.by_team[tid] = mine
        t = inp.teams.set_index("team_id")
        self.teams = t
        self.env: dict[int, np.ndarray] = {}
        for tid, mine in self.by_team.items():
            v = float(t.env_var.get(tid, 0.0)) if tid in t.index else 0.0
            rng = np.random.default_rng([seed, int(tid)])
            self.env[tid] = rng.gamma(1 / v, v, (n_sims, len(mine))) if v > 0 else np.ones((n_sims, len(mine)))

    def factor(self, tid: int, col: str) -> np.ndarray:
        mine = self.by_team.get(tid)
        if mine is None:
            return np.zeros(0)
        return mine.opp.map(self.teams[col]).fillna(1.0).to_numpy()


def _rink(inp: ProjectionInputs, venues: np.ndarray, stat: str) -> np.ndarray:
    r = inp.rink[inp.rink.stat == stat].set_index("venue_id").factor_shrunk if len(inp.rink) else pd.Series(dtype=float)
    return pd.Series(venues).map(r).fillna(1.0).to_numpy()


def _availability(rng, p_spell, lengths, n_sims, n_g, out_now: int = 0) -> np.ndarray:
    avail = np.ones((n_sims, n_g), dtype=bool)
    left = np.zeros(n_sims, dtype=int)
    if out_now >= OUT_MIN_GAMES:  # already out: draw a spell at least that long, miss what remains of it
        longer = lengths[lengths > out_now]
        total = rng.choice(longer, n_sims) if len(longer) else np.full(n_sims, out_now + 1)
        left = total - out_now
    for g in range(n_g):
        start = (left == 0) & (rng.random(n_sims) < p_spell)
        if start.any():
            left[start] = rng.choice(lengths, start.sum())
        out = left > 0
        avail[:, g] = ~out
        left[out] -= 1
    return avail


def _skater(row, inp: ProjectionInputs, tg: _TeamGames, ovr: dict, n_sims: int, seed: int) -> dict[str, np.ndarray]:
    pid, tid = int(row.player_id), row.team_id
    rng = np.random.default_rng([seed, pid])
    zero = {c: np.zeros(n_sims) for c in (*SKATER_CATS, "GP")}
    mine = tg.by_team.get(tid)
    o = ovr.get(pid)
    if mine is None or len(mine) == 0 or (o and o.exclude):
        return zero
    n_g = len(mine)
    mult = inp.var_multiplier.get(row.position_group, 1.0)
    rate = {k: _gamma(rng, getattr(row, f"{k}_mean"), getattr(row, f"{k}_var") * mult, n_sims)
            for k in ("ev_points", "ppp", "shp", "sog", "hits", "blocks", "pim", "fow", "fol", "takeaways", "giveaways")}
    gs = _beta(rng, row.goal_share_mean, row.goal_share_var * mult, n_sims)
    avail = _availability(rng, float(row.p_spell), inp.spell_lengths, n_sims, n_g, int(getattr(row, "out_now", 0) or 0))
    if o and o.out_until:
        avail[:, (mine.date < o.out_until).to_numpy()] = False
    toi_pp = np.full((n_sims, n_g), float(row.toi_pp_pg))
    if o and o.pp_share is not None:
        toi_pp[:] = o.pp_share * row.team_pp_min_pg
    else:
        p_move, deltas = inp.pp_move
        if p_move > 0 and len(deltas):
            moved = rng.random(n_sims) < p_move
            at = rng.integers(0, n_g, n_sims)
            delta = rng.choice(deltas, n_sims) * row.team_pp_min_pg
            after = np.arange(n_g)[None, :] >= at[:, None]
            toi_pp = np.maximum(0.0, toi_pp + np.where(moved[:, None] & after, delta[:, None], 0.0))
    env = tg.env[tid]
    opp = tg.factor(tid, "xga_factor")[None, :]
    a = avail.astype(float)
    ev_min, sh_min = a * row.toi_ev_pg, a * row.toi_sh_pg
    pp_min = a * toi_pp
    all_min = ev_min + pp_min + sh_min
    lam = {
        "ev": rate["ev_points"] * (ev_min * env * opp).sum(1) * row.env_ratio,
        "pp": rate["ppp"] * (pp_min * env * opp).sum(1) * row.env_ratio,
        "sh": rate["shp"] * (sh_min * env).sum(1),
        "SOG": rate["sog"] * (all_min * opp).sum(1),
        "PIM": rate["pim"] * all_min.sum(1), "FOW": rate["fow"] * all_min.sum(1), "FOL": rate["fol"] * all_min.sum(1),
    }
    venues = mine.home_id.to_numpy()
    for stat, cat in RINK_COLS.items():
        lam[cat] = rate[stat] * (all_min * _rink(inp, venues, stat)[None, :]).sum(1)
    pts = {k: rng.poisson(lam[k]) for k in ("ev", "pp", "sh")}
    goals = {k: rng.binomial(pts[k], gs) for k in pts}
    out = {c: rng.poisson(lam[c]).astype(float) for c in ("SOG", "PIM", "FOW", "FOL", "HIT", "BLK", "TK", "GV")}
    t = tg.teams.loc[tid] if tid in tg.teams.index else None
    xgf, xga = (float(t.xgf60), float(t.xga60)) if t is not None else (0.0, 0.0)
    out["PLUSMINUS"] = (rng.poisson(xgf / 60 * (ev_min * env).sum(1)) - rng.poisson(xga / 60 * ev_min.sum(1))).astype(float)
    out["G"] = (goals["ev"] + goals["pp"] + goals["sh"]).astype(float)
    out["PTS"] = (pts["ev"] + pts["pp"] + pts["sh"]).astype(float)
    out["A"] = out["PTS"] - out["G"]
    out["PPG"], out["PPP"] = goals["pp"].astype(float), pts["pp"].astype(float)
    out["PPA"] = out["PPP"] - out["PPG"]
    out["SHG"], out["SHP"] = goals["sh"].astype(float), pts["sh"].astype(float)
    out["SHA"] = out["SHP"] - out["SHG"]
    out["GP"] = a.sum(1)
    return out


def _goalies(inp: ProjectionInputs, tg: _TeamGames, ovr: dict, n_sims: int, seed: int) -> dict[str, np.ndarray]:
    """Pass 1, per team: who starts, shots on him, saves, goals against. Pass 2, per game: the two sides are paired,
    so a team's goals are the other goalie's goals against and every game has exactly one winner."""
    gl = inp.goalies.reset_index(drop=True)
    res = {c: np.zeros((len(gl), n_sims)) for c in (*GOALIE_CATS, "GS")}
    mult = inp.var_multiplier.get("G", 1.0)
    pos = {tid: dict(zip(mine.game_id, range(len(mine)))) for tid, mine in tg.by_team.items()}
    side: dict[tuple, tuple] = {}  # (team, game_id) -> (goalie row index per sim or -1, ga per sim)
    for tid, mine in tg.by_team.items():
        pool = gl[gl.team_id == tid]
        if pool.empty or tid not in tg.teams.index:
            continue
        rng = np.random.default_rng([seed, int(tid), 1])
        idx = pool.index.to_numpy()
        sv = np.stack([_beta(rng, r.sv_mean, r.sv_var * mult, n_sims) for r in pool.itertuples()])  # goalies x sims
        share = pool.start_share.to_numpy(dtype=float)
        top = int(np.argmax(share))
        second = int(np.argsort(share)[-2]) if len(share) > 1 else top
        # starter loses the job: from a random game on, his share and the backup's are swapped (per simulation)
        swapped = rng.random(n_sims) < inp.goalie_swap_p if second != top else np.zeros(n_sims, dtype=bool)
        swap_at = rng.integers(0, max(len(mine), 1), n_sims)
        t = tg.teams.loc[tid]
        opp_xgf = tg.factor(tid, "xgf_factor")
        for g, game in enumerate(mine.itertuples()):
            p = share.copy()
            for j, pid in enumerate(pool.player_id):
                o = ovr.get(int(pid))
                if o and (o.exclude or (o.out_until and game.date < o.out_until)):
                    p[j] = 0.0
            if game.b2b:
                p[top] *= inp.b2b_factor
            if p.sum() <= 0:
                continue
            P = np.tile(p, (n_sims, 1))
            flip = swapped & (g >= swap_at)
            P[flip, top], P[flip, second] = p[second], p[top]
            P = P / P.sum(1, keepdims=True)
            starter = (np.cumsum(P, 1) < rng.random(n_sims)[:, None] * 0.999999999).sum(1)
            opp_env = tg.env[game.opp][:, pos[game.opp][game.game_id]] if game.opp in tg.env else 1.0
            sa = rng.poisson(float(t.sa60) * opp_xgf[g] * opp_env, n_sims)
            saves = rng.binomial(sa, sv[starter, np.arange(n_sims)])
            row = idx[starter]
            np.add.at(res["GS"], (row, np.arange(n_sims)), 1)
            np.add.at(res["SA"], (row, np.arange(n_sims)), sa)
            np.add.at(res["SV"], (row, np.arange(n_sims)), saves)
            np.add.at(res["GA"], (row, np.arange(n_sims)), sa - saves)
            side[(tid, game.game_id)] = (row, sa - saves)
    league_ga = float(np.mean([v[1].mean() for v in side.values()])) if side else 3.0
    cols = np.arange(n_sims)
    for game in inp.games.itertuples():
        h, a = side.get((game.home_id, game.game_id)), side.get((game.away_id, game.game_id))
        if h is None and a is None:
            continue
        rng = np.random.default_rng([seed, int(game.game_id), 2])
        ga_h = h[1] if h is not None else rng.poisson(league_ga, n_sims)
        ga_a = a[1] if a is not None else rng.poisson(league_ga, n_sims)
        home_win = (ga_a > ga_h) | ((ga_a == ga_h) & (rng.random(n_sims) < 0.5))   # home goals = away goalie's GA
        tie = ga_a == ga_h
        for me, won, ga in ((h, home_win, ga_h), (a, ~home_win, ga_a)):
            if me is None:
                continue
            row = me[0]
            np.add.at(res["W"], (row, cols), won)
            np.add.at(res["OTL"], (row, cols), ~won & tie)
            np.add.at(res["L"], (row, cols), ~won & ~tie)
            np.add.at(res["SO"], (row, cols), won & (ga == 0))
    keep = gl.reported.astype(bool).to_numpy()
    return {k: v[keep] for k, v in res.items()}


def simulate(inp: ProjectionInputs, n_sims: int = 2000, seed: int = 0) -> dict[str, np.ndarray]:
    tg = _TeamGames(inp, n_sims, seed)
    ovr = {o.player_id: o for o in inp.overrides}
    rows = [_skater(r, inp, tg, ovr, n_sims, seed) for r in inp.skaters.itertuples()]
    cats = (*SKATER_CATS, "GP")
    out = {c: np.stack([r[c] for r in rows]) if rows else np.zeros((0, n_sims)) for c in cats}
    out.update(_goalies(inp, tg, ovr, n_sims, seed))
    return out
