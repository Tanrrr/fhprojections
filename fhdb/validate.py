"""Reconcile the database with official NHL totals and MoneyPuck; write a coverage report."""
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd

from fhdb.fetch import REFETCH_DAYS

EXACT = ("gp", "goals", "assists", "shots", "ppg", "ppp", "shg")
MAX_LIST = 200

OFFICIAL_SQL = """
WITH ours AS (
    SELECT player_id, season, game_type, count(*) AS gp, sum(goals) AS goals, sum(a1 + a2) AS assists,
           sum(sog) AS shots, sum(ppg) AS ppg, sum(ppg + ppa) AS ppp, sum(shg) AS shg, sum(toi) AS toi_s,
           max(date) AS last_date
    FROM player_games GROUP BY ALL
)
SELECT o.player_id, o.season, o.game_type, o.last_date,
       {cols}, o.toi_s AS our_toi, t.toi_s AS off_toi
FROM ours o JOIN official_totals t USING (player_id, season, game_type)
WHERE t.toi_s IS NOT NULL
"""

ONICE_SQL = """
WITH c AS (
    SELECT o.game_id, o.event_id,
           sum((o.team_id = g.home_id AND NOT o.is_goalie)::INT) AS hs,
           sum((o.team_id = g.away_id AND NOT o.is_goalie)::INT) AS aws
    FROM event_on_ice o JOIN games g USING (game_id) GROUP BY ALL
)
SELECT e.season, e.game_id, g.shifts_unusable,
       round(avg((coalesce(c.hs, 0) <> e.home_skaters OR coalesce(c.aws, 0) <> e.away_skaters)::INT), 3) AS share_bad
FROM events e JOIN games g USING (game_id) LEFT JOIN c USING (game_id, event_id)
WHERE NOT e.is_shootout AND e.home_skaters IS NOT NULL AND NOT g.shifts_missing
GROUP BY ALL HAVING share_bad > 0.05 ORDER BY share_bad DESC
"""


def _table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_none_\n"
    df = df.head(MAX_LIST)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(index=False))


def official_mismatches(con, today: date) -> pd.DataFrame:
    cols = ", ".join(f"o.{c} AS our_{c}, t.{c} AS off_{c}" for c in EXACT)
    df = con.execute(OFFICIAL_SQL.format(cols=cols)).df()
    if df.empty:
        return df
    tol = 2 * df["off_gp"] + 5  # shift-derived TOI drifts ~1-2 s/game from official rounding
    bad = (abs(df["our_toi"] - df["off_toi"]) > tol)
    for c in EXACT:
        bad |= df[f"our_{c}"] != df[f"off_{c}"]
    out = df[bad].copy()
    cutoff = pd.Timestamp(today - timedelta(days=REFETCH_DAYS))
    out["label"] = ["stale (re-fetch window)" if pd.Timestamp(d) >= cutoff else "derivation error" for d in out["last_date"]]
    return out


def run(db_path: Path, out: Path, today: date) -> int:
    with duckdb.connect(str(db_path), read_only=True) as con:
        tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
        parts = [f"# fhdb validation report ({today})\n"]

        parts.append("\n## 1. Official totals\n")
        mism = official_mismatches(con, today) if "official_totals" in tables else pd.DataFrame()
        deriv = int((mism["label"] == "derivation error").sum()) if not mism.empty else 0
        parts.append(f"Mismatched player-seasons: {len(mism)} (derivation errors: {deriv})\n\n")
        parts.append(_table(mism))

        parts.append("\n## 2. MoneyPuck\n")
        if "moneypuck_shots" in tables:
            rate = con.execute("SELECT season, count(*) AS our_unblocked, avg(matched::INT) AS match_rate "
                               "FROM shot_compare GROUP BY 1 ORDER BY 1").df()
            parts.append(_table(rate))
            diff = con.execute("""
                WITH o AS (SELECT game_id, count(*) n FROM shots WHERE type <> 'blocked-shot' GROUP BY 1),
                     m AS (SELECT nhl_game_id AS game_id, count(*) n FROM moneypuck_shots GROUP BY 1)
                SELECT game_id, o.n AS ours, m.n AS moneypuck FROM o JOIN m USING (game_id)
                WHERE abs(o.n - m.n) > 2 ORDER BY abs(o.n - m.n) DESC""").df()
            parts.append(f"\nGames with unblocked-shot count off by > 2: {len(diff)}\n\n" + _table(diff))
        else:
            parts.append("_no MoneyPuck data loaded_\n")

        parts.append("\n## 3. Coordinates (% of goals at x > 0, flag < 90%)\n")
        coords = con.execute("""SELECT season, round(100 * avg((x > 0)::INT), 1) AS pct_goals_pos_x,
                                count(*) FILTER (WHERE x IS NULL) AS goals_no_coords
                                FROM shots WHERE is_goal GROUP BY 1 ORDER BY 1""").df()
        coords["flag"] = coords["pct_goals_pos_x"].map(lambda v: "LOW" if v < 90 else "")
        parts.append(_table(coords))

        parts.append("\n## 4. Coverage\n")
        cov = con.execute("""
            SELECT g.season, count(*) AS games, sum(g.shifts_missing::INT) AS games_missing_shifts,
                   sum(g.shifts_unusable::INT) AS games_unusable_shifts,
                   (SELECT count(DISTINCT game_id) FROM shots s WHERE s.season = g.season AND s.x IS NULL) AS games_missing_coords,
                   (SELECT count(*) FROM build_errors b WHERE b.season = g.season) AS build_errors
            FROM games g GROUP BY g.season ORDER BY g.season""").df()
        parts.append(_table(cov))
        build_errors = int(cov["build_errors"].sum()) if not cov.empty else 0

        parts.append("\n## 5. Shift on-ice counts vs official strength (games with > 5% of events disagreeing)\n")
        parts.append(_table(con.execute(ONICE_SQL).df()))
        if build_errors:
            parts.append("\n### Build errors\n" + _table(con.execute("SELECT * FROM build_errors").df()))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(parts), encoding="utf-8")
    return deriv + build_errors
