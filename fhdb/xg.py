"""`fhdb xg`: arena-adjust, featurise, score out of sample, calibrate, flurry, skills; write DuckDB tables."""
import hashlib
import json
import logging
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from fhdb.xg_arena import arena_adjust, load_shots
from fhdb.xg_features import FEATURES, add_features
from fhdb.xg_model import PARAM_GRID, XgError, calibrate, completed_seasons, flurry, score_loso, season_shifts
from fhdb.xg_skills import choose_lambdas, skill_tables

log = logging.getLogger(__name__)

SLICE_COLS = ["shot_type", "distance_adj", "angle", "is_rebound", "is_rush", "lateral", "off_wing", "strength",
              "empty_net", "score_capped", "period"]


def model_version(today: date) -> str:
    digest = hashlib.sha1(json.dumps([FEATURES, PARAM_GRID]).encode()).hexdigest()[:7]
    return f"{today:%Y%m%d}-{digest}"


def _write(con, name: str, df: pd.DataFrame) -> None:
    con.register("_df", df)
    con.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM _df')
    con.unregister("_df")


def _drift(feat: pd.DataFrame, scores: pd.DataFrame, xg_cal: pd.Series, shifts: dict[int, float]) -> pd.DataFrame:
    d = pd.DataFrame({"season": scores["season"], "goal": feat["is_goal"].astype(int), "xg": scores["xg"], "xg_cal": xg_cal})
    out = d.groupby("season").agg(shots=("goal", "size"), goals=("goal", "sum"), sum_xg=("xg", "sum"),
                                  sum_xg_cal=("xg_cal", "sum")).reset_index()
    out["shift"] = out["season"].map(shifts)
    return out


def run(db_path: Path, model_root: Path, today: date) -> dict:
    with duckdb.connect(str(db_path)) as con:
        shots = load_shots(con)
        completed = completed_seasons(con.execute("SELECT season, game_type, date, home_id, away_id, home_score, away_score FROM games").df(), today)
        if len(completed) < 2:
            raise XgError(f"need 2 completed seasons, have {len(completed)}")
        adjusted, arena_tbl = arena_adjust(shots)
        feat = add_features(adjusted)
        version = model_version(today)
        log.info("xg %s: %d shots, completed seasons %s", version, len(feat), completed)
        scores, _ = score_loso(feat, completed, Path(model_root) / version)
        xg_cal = calibrate(scores, feat["is_goal"], completed)
        base = feat[["game_id", "period", "shooter_team_id", "game_seconds"]].assign(xg_cal=xg_cal)
        xg_flurry = flurry(base)
        skills_in = feat[["season", "shooter_id", "goalie_id", "is_goal", "empty_net"]].assign(xg_cal=xg_cal)
        lam_s, lam_g = choose_lambdas(skills_in, completed)
        log.info("skill penalties: shooter %s, goalie %s", lam_s, lam_g)
        shooter_skill, goalie_skill, xg_adj = skill_tables(skills_in, lam_s, lam_g)
        xg_shots = scores.assign(xg_cal=xg_cal, xg_flurry=xg_flurry, xg_adj=xg_adj, model_version=version)
        slices = feat[SLICE_COLS].copy()
        slices["shot_type"] = slices["shot_type"].astype(object)
        xg_shots = pd.concat([xg_shots, slices], axis=1)
        _write(con, "xg_shots", xg_shots)
        _write(con, "shooter_skill", shooter_skill)
        _write(con, "goalie_skill", goalie_skill)
        _write(con, "arena_adjust", arena_tbl)
        _write(con, "xg_drift", _drift(feat, scores, xg_cal, season_shifts(scores, feat["is_goal"], completed)))
    return {"model_version": version, "shots": len(xg_shots), "completed": completed}
