"""`fhdb project`: rest-of-season projections for every rostered player, under the user's scoring."""
import logging
import time
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from fhdb.cli import current_season
from fhdb.proj_config import ConfigError, load_overrides, load_scoring
from fhdb.proj_inputs import constants_from_db
from fhdb.proj_output import player_meta, summarize, to_date_stats
from fhdb.proj_sim import build_inputs, simulate
from fhdb.study_data import goalie_game_panel, player_game_panel, team_game_panel

log = logging.getLogger(__name__)

SIMS_FILE = "projection_sims.npz"
TOP_SKATERS, TOP_GOALIES = 300, 60
MD_COLS = ["name", "position", "team_id", "exp_games", "fp_p10", "fp_p50", "fp_p90", "range", "fp_to_date", "full_p50", "note"]


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}


def _write(con, name: str, df: pd.DataFrame) -> None:
    con.register("_df", df)
    con.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM _df')
    con.unregister("_df")


def _var_multiplier(con) -> dict:
    if "projection_calibration" not in _tables(con):
        return {"F": 1.0, "D": 1.0, "G": 1.0}
    df = con.execute("SELECT position_group, multiplier FROM projection_calibration").df()
    return {"F": 1.0, "D": 1.0, "G": 1.0, **dict(zip(df.position_group, df.multiplier))}


def _finish(con, meta, sims, scoring, as_of, season, out_dir: Path) -> pd.DataFrame:
    players = con.execute("SELECT player_id, first_name, last_name, position FROM players").df()
    df = summarize(meta, sims, scoring, to_date_stats(con, season, as_of))
    df = df.merge(players, on="player_id", how="left")
    df["name"] = (df.first_name.fillna("") + " " + df.last_name.fillna("")).str.strip()
    df["position"] = df.position.fillna(df.position_group)
    df["as_of"], df["scoring_hash"] = as_of, scoring.digest
    df = df.drop(columns=["first_name", "last_name"])
    _write(con, "projections", df)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "projections.csv", index=False)
    (out_dir / "projections.md").write_text(_markdown(df, as_of, scoring), encoding="utf-8")
    return df


def _markdown(df: pd.DataFrame, as_of: date, scoring) -> str:
    def table(d):
        d = d[MD_COLS].round(1)
        head = "| " + " | ".join(MD_COLS) + " |\n|" + "---|" * len(MD_COLS) + "\n"
        return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in d.itertuples(index=False))
    sk = df[df.kind == "skater"].head(TOP_SKATERS)
    gl = df[df.kind == "goalie"].head(TOP_GOALIES)
    return (f"# Rest-of-season projections (as of {as_of}, scoring {scoring.digest})\n\n"
            "fp_p10 / fp_p50 / fp_p90: floor / typical / ceiling fantasy points for the rest of the season. "
            "range = p90 - p10 (risk and upside). full_p50 = points so far + typical rest of season.\n\n"
            f"## Skaters (top {TOP_SKATERS})\n\n{table(sk)}\n## Goalies (top {TOP_GOALIES})\n\n{table(gl)}")


def run(db_path: Path, scoring_path: Path, overrides_path: Path | None, n_sims: int, seed: int, as_of: date,
        out_dir: Path) -> pd.DataFrame:
    t0 = time.time()
    scoring = load_scoring(scoring_path)
    season = current_season(as_of)
    with duckdb.connect(str(db_path)) as con:
        tables = _tables(con)
        for need in ("schedule", "stat_reliability"):
            if need not in tables:
                raise ConfigError(f"table {need} missing: run fhdb build / fhdb study first")
        players = con.execute("SELECT * FROM players").df()
        overrides = load_overrides(overrides_path, players)
        panels = {"player": player_game_panel(con), "goalie": goalie_game_panel(con), "team": team_game_panel(con)}
        schedule = con.execute("SELECT * FROM schedule").df()
        rosters = con.execute("SELECT * FROM rosters").df() if "rosters" in tables else \
            pd.DataFrame(columns=["player_id", "team_id", "position"])
        careers = con.execute("SELECT * FROM career_seasons").df() if "career_seasons" in tables else pd.DataFrame()
        shooter = con.execute("SELECT * FROM shooter_skill").df() if "shooter_skill" in tables else None
        reg = schedule[(schedule.season == season) & (schedule.game_type == 2)]
        end = scoring.end_date or (pd.to_datetime(reg.date).max().date() if len(reg) else as_of)
        inp = build_inputs(panels, players, careers, constants_from_db(con), schedule, rosters, as_of, season, end,
                           overrides, shooter, _var_multiplier(con))
        log.info("project: %d skaters, %d goalies, %d games left, %d sims", len(inp.skaters),
                 int(inp.goalies.reported.sum()), len(inp.games), n_sims)
        sims = simulate(inp, n_sims, seed)
        meta = player_meta(inp)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / SIMS_FILE, **{k: v.astype(np.float32) for k, v in sims.items()})
        _write(con, "projection_meta", meta.assign(row=range(len(meta)), as_of=as_of, season=season, end_date=end))
        df = _finish(con, meta, sims, scoring, as_of, season, out_dir)
        _write(con, "projection_runs", pd.DataFrame([{
            "as_of": as_of, "season": season, "end_date": end, "sims": n_sims, "seed": seed,
            "scoring_hash": scoring.digest, "var_multiplier": str(inp.var_multiplier),
            "elapsed_s": round(time.time() - t0, 1)}]))
    return df


def rescore(db_path: Path, scoring_path: Path, out_dir: Path) -> pd.DataFrame:
    """Re-apply a scoring to the last run's saved simulations (no re-simulation)."""
    scoring = load_scoring(scoring_path)
    f = out_dir / SIMS_FILE
    if not f.exists():
        raise ConfigError("no saved simulations: run fhdb project first")
    sims = {k: v.astype(float) for k, v in np.load(f).items()}
    with duckdb.connect(str(db_path)) as con:
        meta = con.execute("SELECT * FROM projection_meta ORDER BY row").df()
        as_of, season = pd.Timestamp(meta.as_of.iloc[0]).date(), int(meta.season.iloc[0])
        ran_to = pd.Timestamp(meta.end_date.iloc[0]).date()
        if scoring.end_date and scoring.end_date != ran_to:
            raise ConfigError(f"end_date changed ({ran_to} -> {scoring.end_date}): run fhdb project to re-simulate")
        return _finish(con, meta.drop(columns=["row", "as_of", "season", "end_date"]), sims, scoring, as_of, season,
                       out_dir)
