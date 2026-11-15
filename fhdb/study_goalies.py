"""Goalie track: how much of wins/shutouts is the team vs the goalie, and how stable the starter's job is."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from fhdb.study_reliability import MIN_STARTS, reliability

GOALIE_CUTS = (5, 10, 20, 30)
REMAIN = 10
EPS = 1e-9


def _r2(y: np.ndarray, X: np.ndarray) -> float:
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return float(1 - resid.var() / y.var()) if y.var() > 0 else float("nan")


def _wins(starts: pd.DataFrame, tpanel: pd.DataFrame) -> dict:
    d = starts.merge(tpanel[["game_id", "team_id", "gf"]], on=["game_id", "team_id"])
    s = d.groupby(["player_id", "season"]).agg(n=("games", "sum"), wins=("win", "sum"), gf=("gf", "sum"),
                                               xga=("xga", "sum"), gsax=("gsax", "sum"))
    s = s[s.n >= MIN_STARTS]
    y, team, goalie = (s.wins / s.n).to_numpy(), ((s.gf - s.xga) / s.n).to_numpy(), (s.gsax / s.n).to_numpy()
    r2t, r2g, both = _r2(y, team), _r2(y, goalie), _r2(y, np.column_stack([team, goalie]))
    return {"finding": "wins_team_share", "position": "G", "cut": None, "value": r2t / (r2t + r2g),
            "detail": f"R2 team {r2t:.3f}, goalie {r2g:.3f}, joint {both:.3f}, n {len(s)}"}


def _shutouts(starts: pd.DataFrame) -> dict:
    sv = starts.groupby(["player_id", "season"]).apply(
        lambda g: g.saves.sum() / max(g.shots_against.sum(), 1), include_groups=False).rename("sv")
    d = starts.join(sv, on=["player_id", "season"])
    X = np.column_stack([np.ones(len(d)), d.xga, d.sv])
    y = d.shutout.to_numpy(dtype=float)

    def nll(b):
        p = np.clip(1 / (1 + np.exp(-(X @ b))), EPS, 1 - EPS)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum()

    fit = minimize(nll, np.zeros(3), method="BFGS")
    p0 = np.clip(y.mean(), EPS, 1 - EPS)
    null = -(y * np.log(p0) + (1 - y) * np.log(1 - p0)).sum()
    p = 1 / (1 + np.exp(-(X @ fit.x)))
    k = reliability(d.assign(resid=y - p), "resid", "games", ("player_id", "season"), "diff")["K_split"]
    return {"finding": "shutout_pseudo_r2", "position": "G", "cut": None, "value": float(1 - fit.fun / null),
            "detail": f"residual shutout rate K_split {k:.1f} starts"}


def _shares(starts: pd.DataFrame, tpanel: pd.DataFrame, cut: int) -> pd.DataFrame:
    """Per goalie-team-season: share of the team's first `cut` games he started, and of the rest."""
    t = tpanel.sort_values("date").assign(idx=lambda d: d.groupby(["team_id", "season"]).cumcount(),
                                          n=lambda d: d.groupby(["team_id", "season"]).game_id.transform("size"))
    t = t[t.n >= cut + REMAIN]
    d = starts.merge(t[["game_id", "team_id", "idx", "n"]], on=["game_id", "team_id"])
    d["first"] = d.idx < cut
    g = d.groupby(["player_id", "team_id", "season"]).agg(first=("first", "sum"), total=("first", "size"),
                                                          n=("n", "first"))
    return pd.DataFrame({"first_share": g["first"] / cut, "rest_share": (g.total - g["first"]) / (g.n - cut)})


def goalie_findings(gpanel: pd.DataFrame, tpanel: pd.DataFrame, completed: list[int]) -> pd.DataFrame:
    starts = gpanel[gpanel.season.isin(completed) & gpanel.started.astype(bool)]
    tp = tpanel[tpanel.season.isin(completed)]
    out = [_wins(starts, tp), _shutouts(starts)]
    for cut in GOALIE_CUTS:
        s = _shares(starts, tp, cut)
        if len(s) < 3:
            continue
        lead = s[s.first_share > 0.5]
        out.append({"finding": "start_share_stability", "position": "G", "cut": cut,
                    "value": float(np.corrcoef(s.first_share, s.rest_share)[0, 1]), "detail": f"n {len(s)}"})
        out.append({"finding": "starter_lost_job", "position": "G", "cut": cut,
                    "value": float((lead.rest_share < 0.5).mean()) if len(lead) else float("nan"),
                    "detail": f"of {len(lead)} early starters"})
    return pd.DataFrame(out, columns=["finding", "position", "cut", "value", "detail"])
