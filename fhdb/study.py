"""`fhdb study`: the metric stability & predictiveness study end to end (tables + data/study-report.md)."""
import logging
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from fhdb.study_age import age_curves
from fhdb.study_data import AGE_STATS, STATS, Stat, goalie_game_panel, player_game_panel, team_game_panel
from fhdb.study_goalies import goalie_findings
from fhdb.study_prospects import breakout, league_equivalency
from fhdb.study_reliability import run_reliability, stat_rows
from fhdb.study_rink import rink_adjust, rink_factors
from fhdb.study_validate import validate
from fhdb.xg_model import completed_seasons

log = logging.getLogger(__name__)

MIN_SEASONS = 5
HEADLINE = ("goals", "assists", "sog", "ppp", "hits", "blocks", "sh_pct", "sv_pct", "pp_share", "wins_ps")
MAX_ROWS = 60


class StudyError(Exception):
    pass


def _den_per_game(panels, rel: pd.DataFrame, stats: tuple[Stat, ...], seasons: list[int]) -> pd.Series:
    by = {s.name: s for s in stats}
    out = []
    for r in rel.itertuples():
        rows, _ = stat_rows(panels, by[r.stat], r.position, seasons)
        den = rows[by[r.stat].den].fillna(0)  # games with no exposure (no PP time, no shots) still cost a game
        out.append(float(den.mean()) if len(den) and den.sum() > 0 else np.nan)
    return pd.Series(out, index=rel.index)


def analyse(panels: dict[str, pd.DataFrame], players: pd.DataFrame, careers: pd.DataFrame, completed: list[int],
            stats: tuple[Stat, ...] = STATS) -> dict[str, pd.DataFrame]:
    player = panels["player"][panels["player"]["season"].isin(completed)]
    rink = rink_factors(player)
    adj = {**panels, "player": rink_adjust(panels["player"], rink)}
    log.info("study: reliability")
    rel, pers = run_reliability(adj, completed, stats)
    rel["den_per_game"] = _den_per_game(adj, rel, stats, completed)
    done = {k: v[v["season"].isin(completed)] for k, v in adj.items()}  # in-progress season out of age/breakout
    log.info("study: age curves")
    age = age_curves(done, players, rel, tuple(s.name for s in stats if s.name in AGE_STATS))
    log.info("study: rest-of-season validation")
    val, skipped, moves = validate(adj, players, completed, stats)
    log.info("study: prospects")
    equiv = league_equivalency(careers, players)
    effect, model = breakout(done["player"], careers, players, equiv, age, rel)
    goalies = goalie_findings(panels["goalie"], panels["team"], completed)
    return {"rink_bias": rink, "stat_reliability": rel, "stat_persistence": pers, "ros_validation": val,
            "ros_skipped": skipped, "pp_share_moves": moves, "age_curve": age, "league_equivalency": equiv,
            "prospect_effect": effect, "prospect_model": model, "goalie_findings": goalies}


def _table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_none_\n"
    extra = f"\n_{len(df) - MAX_ROWS} more rows in the database table_\n" if len(df) > MAX_ROWS else ""
    df = df.head(MAX_ROWS).round(4)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(index=False)) + extra


def _summary(t: dict[str, pd.DataFrame]) -> str:
    rel, pers = t["stat_reliability"], t["stat_persistence"]
    lines = []
    for stat in HEADLINE:
        for r in rel[rel.stat == stat].itertuples():
            p = pers[(pers.stat == stat) & (pers.position == r.position)]
            rho = p.iloc[0].rho if len(p) else float("nan")
            games = r.K / r.den_per_game if r.den_per_game and np.isfinite(r.K) else float("nan")
            lines.append(f"- **{stat}** ({r.position}) is half signal after ~{games:.0f} games "
                         f"({r.K:.0f} {r.unit}); year-to-year talent carry-over ρ = {rho:.2f}"
                         + (f" — _{r.flag}_" if r.flag else ""))
    g = t["goalie_findings"].set_index("finding")
    if "wins_team_share" in g.index:
        lines.append(f"- **Goalie wins** are {g.loc['wins_team_share', 'value']:.0%} team, by explained variance "
                     f"({g.loc['wins_team_share', 'detail']})")
    return "\n".join(lines) + "\n"


def _scoreboard(val: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if val.empty:
        return val, val
    w = val.pivot_table(index=["stat", "position", "cut"], columns="method", values="rmse").reset_index()
    losses = w[w.shrunk > w[["raw", "last_season"]].min(axis=1)]
    return w, losses


def report(t: dict[str, pd.DataFrame]) -> str:
    board, losses = _scoreboard(t["ros_validation"])
    parts = ["# Stability & predictiveness study\n", "\n## Summary\n", _summary(t),
             "\n## Rest-of-season scoreboard (exposure-weighted RMSE; lower is better)\n",
             f"Shrunk loses to a baseline in {len(losses)} of {len(board)} stat × cut cells:\n\n", _table(losses),
             "\n### All cells\n", _table(board)]
    for key in ("stat_reliability", "stat_persistence", "age_curve", "rink_bias", "league_equivalency",
                "prospect_effect", "prospect_model", "goalie_findings", "pp_share_moves", "ros_skipped"):
        parts += [f"\n## {key}\n", _table(t[key])]
    return "".join(parts)


def _write(con, name: str, df: pd.DataFrame) -> None:
    con.register("_df", df)
    con.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM _df')
    con.unregister("_df")


def run(db_path: Path, out: Path, today: date) -> dict[str, pd.DataFrame]:
    with duckdb.connect(str(db_path)) as con:
        games = con.execute("SELECT season, game_type, date, home_id, away_id, home_score, away_score FROM games").df()
        completed = completed_seasons(games, today)
        if len(completed) < MIN_SEASONS:
            raise StudyError(f"need {MIN_SEASONS} completed seasons, have {len(completed)}")
        have = {r[0] for r in con.execute("SELECT DISTINCT season FROM xg_shots").fetchall()}
        missing = [s for s in completed if s not in have]
        if missing:
            raise StudyError(f"xg_shots missing seasons: {missing} (run fhdb xg)")
        panels = {"player": player_game_panel(con), "goalie": goalie_game_panel(con), "team": team_game_panel(con)}
        players = con.execute("SELECT * FROM players").df()
        careers = con.execute("SELECT * FROM career_seasons").df()
        tables = analyse(panels, players, careers, completed)
        for name, df in tables.items():
            _write(con, name, df)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report(tables), encoding="utf-8")
    return tables
