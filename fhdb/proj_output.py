"""Fantasy points under a scoring, percentile summaries, and season-to-date stats."""
from datetime import date

import numpy as np
import pandas as pd

from fhdb.proj_config import GOALIE_CATS, SKATER_CATS, Scoring

FP_PCTS = (10, 25, 50, 75, 90)
CAT_PCTS = (10, 50, 90)

TO_DATE_SKATERS = """
WITH tg AS (
    SELECT actor_id AS player_id, sum((type = 'takeaway')::INT) AS TK, sum((type = 'giveaway')::INT) AS GV
    FROM events WHERE season = ? AND game_type = 2 AND type IN ('takeaway', 'giveaway') AND game_id IN
        (SELECT game_id FROM games WHERE season = ? AND game_type = 2 AND CAST(date AS DATE) < ?)
    GROUP BY 1
)
SELECT pg.player_id, sum(goals) AS G, sum(a1 + a2) AS A, sum(goals + a1 + a2) AS PTS, sum(ppg) AS PPG, sum(ppa) AS PPA,
       sum(ppg + ppa) AS PPP, sum(shg) AS SHG, sum(sha) AS SHA, sum(shg + sha) AS SHP, sum(sog) AS SOG, sum(hits) AS HIT,
       sum(blocks) AS BLK, sum(pim) AS PIM, sum(fow) AS FOW, sum(fol) AS FOL, sum(plus_minus) AS PLUSMINUS,
       any_value(coalesce(tg.TK, 0)) AS TK, any_value(coalesce(tg.GV, 0)) AS GV
FROM player_games pg LEFT JOIN tg USING (player_id)
WHERE pg.season = ? AND pg.game_type = 2 AND CAST(pg.date AS DATE) < ?
GROUP BY 1
"""

TO_DATE_GOALIES = """
SELECT player_id, sum((decision = 'W')::INT) AS W, sum((decision = 'L')::INT) AS L, sum((decision = 'O')::INT) AS OTL,
       sum(saves) AS SV, sum(shots_against) AS SA, sum(goals_against) AS GA, sum(shutout::INT) AS SO
FROM goalie_games WHERE season = ? AND game_type = 2 AND CAST(date AS DATE) < ?
GROUP BY 1
"""


def fantasy_points(sims: dict[str, np.ndarray], weights: dict[str, float], cats: tuple[str, ...]) -> np.ndarray:
    used = [c for c in cats if weights.get(c, 0) and c in sims]
    if not used:
        first = next(iter(sims.values()))
        return np.zeros_like(first, dtype=float)
    return sum(weights[c] * sims[c] for c in used)


def to_date_stats(con, season: int, as_of: date) -> pd.DataFrame:
    sk = con.execute(TO_DATE_SKATERS, [season, season, as_of, season, as_of]).df()
    gl = con.execute(TO_DATE_GOALIES, [season, as_of]).df()
    return pd.concat([sk, gl], ignore_index=True)


def player_meta(inp) -> pd.DataFrame:
    """Identity and schedule columns for every simulated row, in simulation order (skaters, then reported goalies)."""
    remaining = pd.concat([inp.games.home_id, inp.games.away_id]).value_counts()
    sk = inp.skaters
    gl = inp.goalies[inp.goalies.reported.astype(bool)]
    out = pd.concat([
        pd.DataFrame({"kind": "skater", "player_id": sk.player_id, "team_id": sk.team_id,
                      "position_group": sk.position_group, "note": sk.get("note", "")}),
        pd.DataFrame({"kind": "goalie", "player_id": gl.player_id, "team_id": gl.team_id, "position_group": "G", "note": ""}),
    ], ignore_index=True)
    out["games_remaining"] = out.team_id.map(remaining).fillna(0).astype(int)
    return out


def _block(meta: pd.DataFrame, sims: dict, cats: tuple, weights: dict, gp_key: str, to_date: pd.DataFrame) -> pd.DataFrame:
    df = meta.reset_index(drop=True).copy()
    df["exp_games"] = sims[gp_key].mean(axis=1) if len(df) else []
    for c in cats:
        a = sims[c]
        df[f"{c}_mean"] = a.mean(axis=1)
        for q in CAT_PCTS:
            df[f"{c}_p{q}"] = np.percentile(a, q, axis=1)
    fp = fantasy_points(sims, weights, cats)
    for q in FP_PCTS:
        df[f"fp_p{q}"] = np.percentile(fp, q, axis=1) if len(df) else []
    td = to_date.set_index("player_id").reindex(df.player_id)
    df["fp_to_date"] = sum(weights.get(c, 0) * td[c].fillna(0).to_numpy() for c in cats if c in td.columns) \
        if len(df) else []
    return df


def summarize(inp_or_meta, sims: dict[str, np.ndarray], scoring: Scoring, to_date: pd.DataFrame) -> pd.DataFrame:
    meta = player_meta(inp_or_meta) if not isinstance(inp_or_meta, pd.DataFrame) else inp_or_meta
    sk, gl = meta[meta.kind == "skater"], meta[meta.kind == "goalie"]
    to_date = to_date if len(to_date) else pd.DataFrame({"player_id": []})
    parts = [_block(sk, sims, SKATER_CATS, scoring.skater, "GP", to_date)]
    if len(gl):
        parts.append(_block(gl, sims, GOALIE_CATS, scoring.goalie, "GS", to_date))
    out = pd.concat(parts, ignore_index=True)
    out["full_p50"] = out.fp_to_date + out.fp_p50
    out["range"] = out.fp_p90 - out.fp_p10
    return out.sort_values("fp_p50", ascending=False).reset_index(drop=True)
