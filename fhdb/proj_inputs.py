"""Per-player inputs to the season simulation, as of a date: talent posteriors (from step 3 constants), role,
availability, team and goalie context."""
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from fhdb.study_age import age_on
from fhdb.study_prospects import UNDRAFTED, nhle_peak
from fhdb.study_reliability import MIN_GP, persistence, reliability, shrink

# simulated skater rates: name -> (events column, exposure column) in the player panel
SKATER_RATES = {"ev_points": ("ev_points", "toi_ev_min"), "ppp": ("ppp", "toi_pp_min"), "shp": ("shp", "toi_sh_min"),
                "sog": ("sog", "toi_min"), "hits": ("hits", "toi_min"), "blocks": ("blocks", "toi_min"),
                "pim": ("pim", "toi_min"), "fow": ("fow", "toi_min"), "fol": ("fol", "toi_min"),
                "takeaways": ("takeaways", "toi_min"), "giveaways": ("giveaways", "toi_min")}
SCORING_RATES = ("ev_points", "ppp")
AGE_KEY = {"ev_points": "points", "ppp": "points", "sog": "sog", "hits": "hits", "blocks": "blocks"}
FIT_HERE = {"fol": ("fol", "toi_min", "rate"), "goal_share": ("goals", "points", "prop")}
POSITION_MEAN_ONLY = ("shp",)
BREAKOUT_MAX_AGE = 24
BREAKOUT_CLIP = (0.8, 1.5)
NHLE_CLIP = (0.3, 1.5)
GOAL_SHARE_CLIP = (0.1, 0.9)


@dataclass
class Constants:
    rel: pd.DataFrame
    pers: pd.DataFrame
    age: pd.DataFrame
    prospect_model: pd.DataFrame
    equiv: pd.DataFrame
    rink: pd.DataFrame
    pp_moves: pd.DataFrame
    goalie_findings: pd.DataFrame


def constants_from_db(con) -> Constants:
    q = lambda t: con.execute(f'SELECT * FROM "{t}"').df()  # noqa: E731
    return Constants(q("stat_reliability"), q("stat_persistence"), q("age_curve"), q("prospect_model"),
                     q("league_equivalency"), q("rink_bias"), q("pp_share_moves"), q("goalie_findings"))


def constants_from_fit(panels, players, careers, seasons) -> Constants:
    """Step 3 constants fitted on `seasons` only, skipping the study's own rest-of-season validation (slow);
    the PP-share moves the simulation needs are computed directly."""
    from fhdb.study_age import age_curves
    from fhdb.study_data import AGE_STATS
    from fhdb.study_goalies import goalie_findings
    from fhdb.study_prospects import breakout, league_equivalency
    from fhdb.study_reliability import run_reliability
    from fhdb.study_rink import rink_adjust, rink_factors
    seasons = list(seasons)
    sub = {k: v[v["season"].isin(seasons)] for k, v in panels.items()}
    rink = rink_factors(sub["player"])
    adj = {**sub, "player": rink_adjust(sub["player"], rink)}
    rel, pers = run_reliability(adj, seasons)
    age = age_curves(adj, players, rel, AGE_STATS)
    equiv = league_equivalency(careers, players) if len(careers) else pd.DataFrame(columns=["league", "position", "factor"])
    _, model = breakout(adj["player"], careers, players, equiv, age, rel) if len(careers) else (None, pd.DataFrame())
    return Constants(rel, pers, age, model, equiv, rink, pp_moves_at(adj["player"]),
                     goalie_findings(sub["goalie"], sub["team"], seasons))


def pp_moves_at(panel: pd.DataFrame, cut: int = 20, remain: int = 20, move: float = 0.20) -> pd.DataFrame:
    """Skater-seasons whose rest-of-season PP share moved more than `move` from their first `cut` games."""
    p = panel.sort_values("date")
    idx = p.groupby(["player_id", "season"]).cumcount()
    n = p.groupby(["player_id", "season"]).player_id.transform("size")
    p = p[n >= cut + remain].assign(first=(idx < cut))
    g = p.groupby(["player_id", "season", "first"])[["toi_pp_min", "team_pp_min"]].sum().unstack("first")
    share = (g["toi_pp_min"] / g["team_pp_min"].where(g["team_pp_min"] > 0)).dropna()
    share.columns = ["rest_share", "first_share"]
    mv = share[(share.rest_share - share.first_share).abs() > move].reset_index()
    return mv.assign(cut=cut)[["season", "player_id", "cut", "first_share", "rest_share"]]


def posterior(N, D, m0, v0, npu) -> tuple[np.ndarray, np.ndarray]:
    """Gamma-Poisson style update: prior (m0, v0), observed N over D, noise per unit exposure npu."""
    N, D, m0, v0, npu = (np.asarray(a, dtype=float) for a in (N, D, m0, v0, npu))
    k_eff = npu / np.maximum(v0, 1e-15)
    return (N + k_eff * m0) / (D + k_eff), npu / (D + k_eff)


@dataclass
class _Const:
    mu: float
    K: float
    sigma2: float
    npu: float
    rho: float
    flagged: bool


def _const_for(constants: Constants, name: str, pos: str, prior_rows: pd.DataFrame) -> _Const:
    if name in FIT_HERE:
        num, den, kind = FIT_HERE[name]
        rows = prior_rows[prior_rows.position_group == pos]
        gp = rows.groupby(["player_id", "season"])["games"].transform("sum")
        rows = rows[gp >= MIN_GP]
        r = reliability(rows, num, den, kind=kind)
        K = r["K_mom"] if np.isfinite(r["K_mom"]) else r["K_split"]
        rho = persistence(rows, num, den, K)["rho"] if np.isfinite(K) else np.nan
        return _Const(r["mean"], K, r["talent_sd"] ** 2, r.get("noise_per_unit", np.nan), rho, not np.isfinite(r["K_mom"]))
    stat = {"takeaways": "takeaways", "giveaways": "giveaways"}.get(name, name)
    row = constants.rel[(constants.rel.stat == stat) & (constants.rel.position == pos)]
    if row.empty:
        return _Const(np.nan, np.nan, np.nan, np.nan, np.nan, True)
    r = row.iloc[0]
    p = constants.pers[(constants.pers.stat == stat) & (constants.pers.position == pos)]
    npu = r["noise_per_unit"] if np.isfinite(r.get("noise_per_unit", np.nan)) else r["K"] * r["talent_sd"] ** 2
    return _Const(r["mean"], r["K"], r["talent_sd"] ** 2, npu, float(p.iloc[0]["rho"]) if len(p) else np.nan,
                  r.get("flag", "") == "no talent signal")


def _age_delta(constants: Constants, key: str | None, pos: str, age: float) -> float:
    """Relative one-season change at this age (curve delta / position mean)."""
    if key is None or not np.isfinite(age):
        return 0.0
    c = constants.age[(constants.age.stat == key) & (constants.age.position == pos)]
    r = constants.rel[(constants.rel.stat == key) & (constants.rel.position == pos)]
    if c.empty or r.empty:
        return 0.0
    d = dict(zip(c.age, c.delta)).get(int(np.floor(age)), 0.0)
    return float(d / r.iloc[0]["mean"]) if r.iloc[0]["mean"] else 0.0


def _season_totals(rows: pd.DataFrame, num: str, den: str) -> pd.DataFrame:
    rows = rows.dropna(subset=[num, den])  # games without a TOI split (no shift chart) are left out, not zeros
    g = rows.groupby(["player_id", "season"]).agg(N=(num, "sum"), D=(den, "sum"), gp=("games", "sum")).reset_index()
    return g[(g.D > 0) & (g.gp >= MIN_GP)].sort_values("season").groupby("player_id").tail(1)


def _breakout(constants, players_idx, peak, pos_pg_mean, prev_pg, ages, draft_by_id: dict) -> pd.Series:
    m = constants.prospect_model
    m = m[m.stat == "points_pg"].set_index("term")["coef"] if len(m) else pd.Series(dtype=float)
    if m.empty:
        return pd.Series(1.0, index=players_idx)
    draft = players_idx.map(lambda p: draft_by_id.get(p, UNDRAFTED))
    nh = peak.reindex(players_idx)
    cur = prev_pg.reindex(players_idx).fillna(pos_pg_mean)
    extra = (m.get("intercept", 0) + m.get("nhle_peak", 0) * nh.fillna(0) + m.get("has_nhle", 0) * nh.notna()
             + m.get("log_draft", 0) * np.log(np.maximum(draft, 1)) + m.get("current_value", 0) * cur)
    f = (1 + extra / cur.where(cur > 0, pos_pg_mean)).clip(*BREAKOUT_CLIP)
    return f.where(ages.reindex(players_idx) <= BREAKOUT_MAX_AGE, 1.0)



def skater_talent(panel: pd.DataFrame, players: pd.DataFrame, careers: pd.DataFrame, constants: Constants,
                  as_of: date, season: int, rosters: pd.DataFrame | None = None,
                  shooter_skill: pd.DataFrame | None = None) -> pd.DataFrame:
    p = panel[pd.to_datetime(panel["date"]) < pd.Timestamp(as_of)]
    prior_rows, cur_rows = p[p.season < season], p[p.season == season]
    ids = set(cur_rows.player_id)
    pos = cur_rows.sort_values("date").groupby("player_id").position_group.last().to_dict()
    if rosters is not None:
        r = rosters[rosters.position != "G"]
        ids |= set(r.player_id)
        for pid, ps in zip(r.player_id, r.position):
            pos.setdefault(pid, "D" if ps == "D" else "F")
    hist = prior_rows.sort_values("date").groupby("player_id").position_group.last().to_dict()
    for pid in ids:
        pos.setdefault(pid, hist.get(pid, "F"))
    out = pd.DataFrame({"player_id": sorted(ids)})
    out["position_group"] = out.player_id.map(pos)
    born = players.set_index("player_id")["birth_date"] if len(players) else pd.Series(dtype=object)
    out["age"] = [age_on(season, born.get(pid)) for pid in out.player_id]
    draft = players.set_index("player_id")["draft_overall"].dropna().to_dict() if "draft_overall" in players else {}
    out["note"] = [[] for _ in range(len(out))]
    has_hist = out.player_id.isin(set(prior_rows.player_id))
    peak = nhle_peak(careers, players, constants.equiv) if len(careers) and len(constants.equiv) else pd.Series(dtype=float)
    for i in out.index[~has_hist]:
        out.at[i, "note"].append("no NHL history")
    for name in [*SKATER_RATES, "goal_share"]:
        num, den = SKATER_RATES.get(name, ("goals", "points"))
        mean_col, var_col = np.full(len(out), np.nan), np.full(len(out), np.nan)
        for g in ("F", "D"):
            idx = (out.position_group == g).to_numpy()
            if not idx.any():
                continue
            c = _const_for(constants, name, g, prior_rows)
            if not np.isfinite(c.mu) or c.mu <= 0:  # e.g. faceoffs for D: nothing to project
                mean_col[idx], var_col[idx] = 0.0, 0.0
                continue
            sigma2 = c.sigma2 if np.isfinite(c.sigma2) and c.sigma2 > 0 else (c.mu * 0.1) ** 2
            npu = c.npu if np.isfinite(c.npu) and c.npu > 0 else (c.K * sigma2 if np.isfinite(c.K) else c.mu)
            rho = float(np.clip(c.rho if np.isfinite(c.rho) else 0.0, 0.0, 1.0))
            sub = out[idx]
            prev = _season_totals(prior_rows, num, den).set_index("player_id").reindex(sub.player_id)
            K = c.K if np.isfinite(c.K) else npu / sigma2
            prev_val = shrink(prev.N, prev.D, c.mu, K)
            has_prev = prev.N.notna().to_numpy()
            ages = sub.age.to_numpy()
            adelta = np.array([_age_delta(constants, AGE_KEY.get(name), g, a) for a in ages])
            m0 = np.where(has_prev, (c.mu + rho * (prev_val - c.mu)) * (1 + adelta), c.mu)
            rel_prev = np.where(has_prev, prev.D / (prev.D + K), 0.0)
            v0 = sigma2 * (1 - rho ** 2 * np.nan_to_num(rel_prev))
            if name in POSITION_MEAN_ONLY or c.flagged and name not in FIT_HERE:
                m0, v0 = np.full(len(sub), c.mu), np.full(len(sub), sigma2)
            if name in SCORING_RATES:
                m0 = m0 * _scoring_multiplier(constants, sub, prior_rows, peak, has_prev, g, draft)
            if name == "goal_share":
                m0 = _goal_share_prior(constants, sub, prior_rows, g, m0, shooter_skill)
            cur = cur_rows.dropna(subset=[num, den]).groupby("player_id")[[num, den]].sum().reindex(sub.player_id).fillna(0)
            m, v = posterior(cur[num], cur[den], m0, v0, npu)
            mean_col[idx], var_col[idx] = m, v
        out[f"{name}_mean"], out[f"{name}_var"] = mean_col, var_col
    for name in POSITION_MEAN_ONLY:
        for i in out.index:
            out.at[i, "note"].append(f"{name} position mean")
    out["note"] = out.note.map("; ".join)
    return out


def _scoring_multiplier(constants, sub, prior_rows, peak, has_prev, g, draft: dict) -> np.ndarray:
    """Breakout boost (age <= 24) for players with history; NHLe scaling for players without."""
    rel = constants.rel
    row = rel[(rel.stat == "points_pg") & (rel.position == g)]
    pos_pg = float(row.iloc[0]["mean"]) if len(row) else np.nan
    mult = np.ones(len(sub))
    if not np.isfinite(pos_pg) or pos_pg <= 0:
        return mult
    pg = _season_totals(prior_rows, "points", "games")
    prev_pg = pd.Series(shrink(pg.N, pg.D, pos_pg, float(row.iloc[0]["K"])), index=pg.player_id)
    ages = pd.Series(sub.age.to_numpy(), index=sub.player_id)
    br = _breakout(constants, pd.Index(sub.player_id), peak, pos_pg, prev_pg, ages, draft).to_numpy()
    nh = peak.reindex(sub.player_id).to_numpy() if len(peak) else np.full(len(sub), np.nan)
    nhle_mult = np.where(np.isfinite(nh), np.clip(nh / pos_pg, *NHLE_CLIP), 1.0)
    return np.where(has_prev, br, nhle_mult)


def _goal_share_prior(constants, sub, prior_rows, g, m0, shooter_skill) -> np.ndarray:
    """(shrunk ixG/60 + finishing GAx per shot x shrunk SOG/60) / shrunk points/60, from prior seasons."""
    def rate(stat):
        r = constants.rel[(constants.rel.stat == stat) & (constants.rel.position == g)]
        rows = prior_rows[prior_rows.player_id.isin(sub.player_id)]
        t = rows.groupby("player_id")[[stat, "toi_min"]].sum().reindex(sub.player_id)
        if r.empty:
            return np.full(len(sub), np.nan)
        return shrink(t[stat].fillna(0), t["toi_min"].fillna(0), r.iloc[0]["mean"], r.iloc[0]["K"])
    ixg, sog, pts = rate("ixg"), rate("sog"), rate("points")
    gax = np.zeros(len(sub))
    if shooter_skill is not None and len(shooter_skill):
        s = shooter_skill[shooter_skill.window == "pooled"].set_index("player_id")
        per_shot = (s.gax / s.n_shots.where(s.n_shots > 0)).reindex(sub.player_id)
        gax = per_shot.fillna(0).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        gs = (ixg + gax * sog) / pts
    has = sub.player_id.isin(set(prior_rows.player_id)).to_numpy() & np.isfinite(gs)
    return np.where(has, np.clip(gs, *GOAL_SHARE_CLIP), m0)


# ---- role, availability, team and goalie context ---------------------------------------------------------------

ROLE_STATS = ("toi_ev_pg", "toi_pp_pg", "toi_sh_pg")
PP_MOVE_CUT = 20
SPELL_PRIOR_GAMES = 82
HISTORY_SEASONS = 3
START_PRIOR = 10
NO_HISTORY_SHARE = 0.3


def _rho(constants: Constants, stat: str, pos: str) -> float:
    pr = constants.pers[(constants.pers.stat == stat) & (constants.pers.position == pos)]
    return float(np.clip(pr.iloc[0]["rho"], 0, 1)) if len(pr) and np.isfinite(pr.iloc[0]["rho"]) else 0.0


def _prior_posterior(prev: pd.DataFrame, cur: pd.DataFrame, num: str, den: str, const_row, rho: float) -> np.ndarray:
    """Posterior mean: last season (shrunk, carried by rho) as prior, this season as data."""
    mu, K = float(const_row["mean"]), float(const_row["K"])
    if not np.isfinite(K):  # no talent signal: everyone is the league mean
        return np.full(len(prev), mu)
    sigma2 = max(float(const_row["talent_sd"]) ** 2, 1e-12)
    npu = K * sigma2
    has = prev[num].notna().to_numpy()
    pv = shrink(prev[num], prev[den], mu, K)
    m0 = np.where(has, mu + rho * (pv - mu), mu)
    v0 = sigma2 * (1 - rho ** 2 * np.where(has, np.nan_to_num(prev[den] / (prev[den] + K)), 0.0))
    m, _ = posterior(cur[num].fillna(0), cur[den].fillna(0), m0, v0, npu)
    return m


def skater_role(panel, constants, as_of, season, rosters=None):
    p = panel[pd.to_datetime(panel["date"]) < pd.Timestamp(as_of)]
    prior_rows, cur_rows = p[p.season < season], p[p.season == season]
    last = cur_rows.sort_values("date").groupby("player_id").agg(team_id=("team_id", "last"),
                                                                 position_group=("position_group", "last"))
    if rosters is not None:
        r = rosters[rosters.position != "G"].drop_duplicates("player_id").set_index("player_id")
        extra = r.loc[r.index.difference(last.index)]
        last = pd.concat([last, pd.DataFrame({"team_id": extra.team_id,
                                              "position_group": np.where(extra.position == "D", "D", "F")},
                                             index=extra.index)])
    out = last.rename_axis("player_id").reset_index()
    for stat in ROLE_STATS:
        num = stat.replace("_pg", "_min")
        col = np.full(len(out), np.nan)
        for g in ("F", "D"):
            idx = (out.position_group == g).to_numpy()
            row = constants.rel[(constants.rel.stat == stat) & (constants.rel.position == g)]
            if not idx.any() or row.empty:
                continue
            ids = out.player_id[idx]
            prev = _season_totals(prior_rows, num, "games").rename(columns={"N": num, "D": "games"}) \
                .set_index("player_id").reindex(ids)
            cur = cur_rows.dropna(subset=[num]).groupby("player_id")[[num, "games"]].sum().reindex(ids)
            col[idx] = _prior_posterior(prev, cur, num, "games", row.iloc[0], _rho(constants, stat, g))
        out[stat] = col
    tpp = cur_rows.drop_duplicates(["game_id", "team_id"]).groupby("team_id").team_pp_min.mean()
    league_pp = float(p.drop_duplicates(["game_id", "team_id"]).team_pp_min.mean())
    out["team_pp_min_pg"] = out.team_id.map(tpp).fillna(league_pp)
    return out, _pp_move(constants, prior_rows)


def _pp_move(constants: Constants, prior_rows: pd.DataFrame) -> tuple[float, np.ndarray]:
    mv = constants.pp_moves
    mv = mv[mv.cut == PP_MOVE_CUT] if len(mv) else mv
    gp = prior_rows.groupby(["player_id", "season"]).games.sum()
    eligible = int((gp >= PP_MOVE_CUT + 20).sum())
    if not eligible or not len(mv):
        return 0.0, np.zeros(0)
    return min(1.0, len(mv) / eligible), (mv.rest_share - mv.first_share).to_numpy(dtype=float)


def availability(panel, schedule, as_of, season) -> tuple[pd.DataFrame, np.ndarray]:
    """Per player: chance an absence spell starts on a given game; league spell lengths (team games missed)."""
    first = season - HISTORY_SEASONS * 10001
    p = panel[(pd.to_datetime(panel["date"]) < pd.Timestamp(as_of)) & (panel.season >= first)]
    tg = p.drop_duplicates(["game_id", "team_id"])[["game_id", "season", "date", "team_id"]].sort_values("date")
    tg["idx"] = tg.groupby(["season", "team_id"]).cumcount()
    played = p.merge(tg[["game_id", "team_id", "idx"]], on=["game_id", "team_id"])
    rows, lengths = [], []
    for (pid, _, _), g in played.groupby(["player_id", "season", "team_id"]):
        gaps = np.diff(np.sort(g.idx.to_numpy())) - 1
        runs = gaps[gaps > 0]
        lengths.extend(runs.tolist())
        rows.append((pid, len(runs), len(g), 0))
    # absence to the end of the season (demotion, season-ending injury) never shows up as a gap between games:
    # count from his last game to his last team's final game; in the current season that spell is still running
    n_team = tg.groupby(["season", "team_id"]).size()
    last = played.sort_values(["date", "idx"]).groupby(["player_id", "season"]).tail(1)
    for pid, s_, tid, i in zip(last.player_id, last.season, last.team_id, last.idx):
        trailing = int(n_team.get((s_, tid), 0) - 1 - i)
        if trailing <= 0:
            continue
        if s_ == season:
            rows.append((pid, 1, 0, trailing))
        else:
            lengths.append(trailing)
            rows.append((pid, 1, 0, 0))
    df = pd.DataFrame(rows, columns=["player_id", "spells", "games", "out_now"]).groupby("player_id", as_index=False).sum()
    df["position_group"] = df.player_id.map(p.groupby("player_id").position_group.last())
    tot = df.groupby("position_group")[["spells", "games"]].sum()
    m = tot.spells / tot.games.clip(lower=1)
    prior = df.position_group.map(m).fillna(float(m.mean()) if len(m) else 0.0)
    df["p_spell"] = (df.spells + SPELL_PRIOR_GAMES * prior) / (df.games + SPELL_PRIOR_GAMES)
    return df[["player_id", "p_spell", "out_now"]], np.asarray(lengths, dtype=int)


def team_context(tpanel, constants, as_of, season) -> pd.DataFrame:
    t = tpanel[pd.to_datetime(tpanel["date"]) < pd.Timestamp(as_of)]
    t_prior, t_cur = t[t.season < season], t[t.season == season]
    teams = sorted(set(t.team_id))
    out = pd.DataFrame({"team_id": teams})
    for stat, num, den in (("gf_pg", "gf", "games"), ("xgf60", "xgf_ev", "ev_min"), ("xga60", "xga_ev", "ev_min"),
                           ("sa60", "sa", "toi_min")):
        row = constants.rel[(constants.rel.stat == stat) & (constants.rel.position == "team")]
        if row.empty:
            out[stat] = np.nan
            continue
        prev = t_prior.groupby(["team_id", "season"])[[num, den]].sum().reset_index().sort_values("season") \
            .groupby("team_id").tail(1).set_index("team_id").reindex(teams)
        cur = t_cur.groupby("team_id")[[num, den]].sum().reindex(teams)
        per = 60.0 if den.endswith("_min") else 1.0  # study rates are per minute; the simulation uses per 60
        out[stat] = per * _prior_posterior(prev, cur, num, den, row.iloc[0], _rho(constants, stat, "team"))
    gf = t.gf.astype(float)
    out["env_var"] = max(0.0, (gf.var() - gf.mean()) / gf.mean() ** 2) if gf.mean() > 0 else 0.0
    out["xgf_factor"] = out.xgf60 / out.xgf60.mean()
    out["xga_factor"] = out.xga60 / out.xga60.mean()
    return out


def env_ratio(panel, teams, role) -> pd.Series:
    """Current team's xGF factor over the minute-weighted factor of the teams his history came from.
    ponytail: past teams are rated at their current strength; per-season team strength if trades need more."""
    f = teams.set_index("team_id").xgf_factor
    hist = panel.groupby(["player_id", "team_id"]).toi_min.sum().reset_index()
    hist["wf"] = hist.team_id.map(f).fillna(1.0) * hist.toi_min
    agg = hist.groupby("player_id")[["wf", "toi_min"]].sum()
    past = (agg.wf / agg.toi_min.where(agg.toi_min > 0)).fillna(1.0)
    now = role.set_index("player_id").team_id.map(f).fillna(1.0)
    return (now / past.reindex(now.index).fillna(now)).rename("env_ratio")


def goalie_inputs(gpanel, rosters, constants, as_of, season) -> tuple[pd.DataFrame, float]:
    g = gpanel[pd.to_datetime(gpanel["date"]) < pd.Timestamp(as_of)]
    starts = g[g.started.astype(bool)]
    cur, prev = starts[starts.season == season], starts[starts.season < season]
    team_games = cur.groupby("team_id").game_id.nunique()
    roster_g = rosters[rosters.position == "G"][["player_id", "team_id"]]
    cur_team = cur.sort_values("date").groupby("player_id").team_id.last()
    pool = pd.concat([roster_g, pd.DataFrame({"player_id": cur_team.index, "team_id": cur_team.values})]) \
        .drop_duplicates("player_id", keep="first").reset_index(drop=True)
    n_cur = cur.groupby("player_id").size()
    last = prev[prev.season == prev.season.max()] if len(prev) else prev
    last_games = last.groupby("team_id").game_id.nunique()
    prev_share = (last.groupby("player_id").size() / last.groupby("player_id").team_id.first().map(last_games)) \
        if len(last) else pd.Series(dtype=float)
    pool["start_share"] = [
        (n_cur.get(pid, 0) + START_PRIOR * prev_share.get(pid, NO_HISTORY_SHARE)) / (team_games.get(tid, 0) + START_PRIOR)
        for pid, tid in zip(pool.player_id, pool.team_id)]
    row = constants.rel[(constants.rel.stat == "sv_pct") & (constants.rel.position == "G")].iloc[0]
    mu, K = float(row["mean"]), float(row["K"])
    sigma2 = max(float(row["talent_sd"]) ** 2, 1e-9)
    tot = g.groupby("player_id")[["saves", "shots_against"]].sum().reindex(pool.player_id).fillna(0)
    if np.isfinite(K):
        m, v = posterior(tot.saves, tot.shots_against, np.full(len(pool), mu), np.full(len(pool), sigma2), K * sigma2)
    else:  # no talent signal: league save % for everyone
        m, v = np.full(len(pool), mu), np.full(len(pool), sigma2)
    pool["sv_mean"], pool["sv_var"], pool["reported"] = m, v, True
    missing = sorted(set(rosters.team_id) - set(pool.team_id))
    repl = pd.DataFrame({"player_id": [-t for t in missing], "team_id": missing, "start_share": 1.0, "sv_mean": mu,
                         "sv_var": sigma2, "reported": False})
    pool = pd.concat([pool, repl], ignore_index=True)
    pool["start_share"] = pool.start_share / pool.groupby("team_id").start_share.transform("sum")
    return pool, _b2b_factor(starts)


def _b2b_factor(starts: pd.DataFrame) -> float:
    """How often a team's top goalie starts the second night of a back-to-back, relative to his overall rate."""
    if starts.empty:
        return 1.0
    s = starts.assign(date=pd.to_datetime(starts.date)).sort_values("date")
    s["b2b"] = s.groupby(["team_id", "season"]).date.diff().dt.days.eq(1)
    top = s.groupby(["team_id", "season"]).player_id.agg(lambda x: x.value_counts().idxmax()).rename("top")
    s = s.join(top, on=["team_id", "season"])
    is_top = s.player_id == s.top
    overall, b2b = is_top.mean(), is_top[s.b2b].mean()
    return float(np.clip(b2b / overall, 0, 1.5)) if overall > 0 and np.isfinite(b2b) else 1.0
