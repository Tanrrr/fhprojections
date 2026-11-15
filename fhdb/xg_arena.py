"""Load the xG shot set and correct rink-specific distance recording bias (Schuckers-Curro CDF matching)."""
import numpy as np
import pandas as pd

NET_X = 89.0
MIN_RINK_SHOTS = 300  # away shots needed in a rink-season before we trust its distance distribution

LOAD_SQL = """
SELECT s.*, g.home_id, g.date
FROM shots s JOIN games g USING (game_id)
WHERE s.type IN ('goal', 'shot-on-goal', 'missed-shot')
  AND s.strength IS DISTINCT FROM '1v0'          -- penalty shots
  AND NOT (s.is_goal AND s.shot_type IS NULL)    -- awarded goals aren't shots
ORDER BY s.game_id, s.game_seconds, s.event_id
"""


def load_shots(con) -> pd.DataFrame:
    return con.execute(LOAD_SQL).df()


def _rink_map(d: np.ndarray, away: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Map distances through the rink's away-shot CDF onto the other rinks' inverse CDF."""
    away = np.sort(away)
    q = np.clip(np.searchsorted(away, d, side="right") / len(away), 0, 1)
    return np.quantile(others, q)


def arena_adjust(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = df.copy()
    dist = out["distance"].to_numpy(dtype=float)
    adj = dist.copy()
    is_away = (out["shooter_team_id"] != out["home_id"]).to_numpy()
    has_d = ~np.isnan(dist)
    rows = []
    for season in out["season"].unique():
        in_season = (out["season"] == season).to_numpy()
        for rink in out.loc[in_season, "home_id"].unique():
            here = in_season & (out["home_id"] == rink).to_numpy()
            away = dist[here & is_away & has_d]
            others = dist[in_season & ~here & is_away & has_d]
            idx = here & has_d
            if len(away) >= MIN_RINK_SHOTS and len(others):
                adj[idx] = _rink_map(dist[idx], away, others)
            shift = adj[idx] - dist[idx]
            rows.append({"home_id": int(rink), "season": int(season), "n": int(len(away)),
                         "median_shift_ft": float(np.median(shift)) if len(shift) else 0.0})
    ang = np.radians(out["angle"].to_numpy(dtype=float))
    sign = np.where(out["y"].to_numpy(dtype=float) < 0, -1.0, 1.0)
    out["distance_adj"] = adj
    out["x_adj"] = NET_X - adj * np.cos(ang)
    out["y_adj"] = sign * adj * np.sin(ang)
    return out, pd.DataFrame(rows)
