"""Backtest: project past seasons from their 20- and 41-game marks without seeing the future, compare to what
happened, and (only if ranges miss) fit one variance multiplier per position group by nested leave-one-season-out."""
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from fhdb import proj_inputs
from fhdb.proj_config import GOALIE_CATS, SKATER_CATS, Scoring, load_scoring
from fhdb.proj_output import fantasy_points, summarize
from fhdb.proj_sim import build_inputs, simulate
from fhdb.study_data import goalie_game_panel, player_game_panel, team_game_panel
from fhdb.xg_model import completed_seasons

CUTS = (20, 41)
BAND = (0.75, 0.85)
TARGET = 0.80
GRID = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
TOP = {"F": 300, "D": 300, "G": 60}
NO_ROSTERS = pd.DataFrame(columns=["player_id", "team_id", "position"])

# actual category totals from panel columns (missing columns count as 0)
SKATER_ACTUAL = {"G": "goals", "A": "assists", "PTS": "points", "PPP": "ppp", "SHP": "shp", "PPG": "ppg", "SHG": "shg",
                 "SOG": "sog", "HIT": "hits", "BLK": "blocks", "PIM": "pim", "FOW": "fow", "FOL": "fol",
                 "PLUSMINUS": "plus_minus", "TK": "takeaways", "GV": "giveaways"}
GOALIE_ACTUAL = {"W": "win", "L": "loss", "OTL": "otl", "SV": "saves", "SA": "shots_against", "GA": "ga", "SO": "shutout"}


def schedule_from_team_panel(tpanel: pd.DataFrame) -> pd.DataFrame:
    home = tpanel[tpanel.team_id == tpanel.venue_id].drop_duplicates("game_id")
    return pd.DataFrame({"game_id": home.game_id, "season": home.season, "game_type": 2,
                         "date": pd.to_datetime(home.date).dt.date, "home_id": home.team_id, "away_id": home.opp_id,
                         "final": True})


def as_of_dates(games: pd.DataFrame, season: int) -> dict[int, date]:
    """The day after the median team played its Nth regular-season game."""
    g = games[(games.season == season) & (games.game_type == 2)]
    long = pd.concat([g[["date", "home_id"]].rename(columns={"home_id": "team"}),
                      g[["date", "away_id"]].rename(columns={"away_id": "team"})])
    long["date"] = pd.to_datetime(long.date)
    long = long.sort_values("date")
    long["n"] = long.groupby("team").cumcount() + 1
    out = {}
    for cut in CUTS:
        d = long[long.n == cut].date
        if len(d):
            out[cut] = (d.sort_values().iloc[len(d) // 2] + timedelta(days=1)).date()
    return out


def truncate(panels: dict, season: int, as_of: date) -> dict:
    out = {}
    for k, p in panels.items():
        keep = (p.season < season) | ((p.season == season) & (pd.to_datetime(p.date) < pd.Timestamp(as_of)))
        out[k] = p[keep]
    return out


def _actual(panels: dict, season: int, as_of: date) -> pd.DataFrame:
    rows = []
    for key, cats in (("player", SKATER_ACTUAL), ("goalie", GOALIE_ACTUAL)):
        p = panels[key]
        p = p[(p.season == season) & (pd.to_datetime(p.date) >= pd.Timestamp(as_of))]
        if key == "goalie":
            p = p[p.started.astype(bool)]
        t = pd.DataFrame({cat: (p[col] if col in p else 0) for cat, col in cats.items()}).assign(player_id=p.player_id)
        t = t.groupby("player_id").sum()
        if key == "player":
            t["PPA"], t["SHA"] = t.PPP - t.PPG, t.SHP - t.SHG
        rows.append(t)
    return pd.concat(rows).reset_index()


def _actual_fp(proj: pd.DataFrame, act: pd.DataFrame, scoring: Scoring) -> list[float]:
    """Actual rest-of-season fantasy points; a projected player with no games after the cut scored 0."""
    out = []
    for pid, kind in zip(proj.player_id, proj.kind):
        if pid not in act.index:
            out.append(0.0)
            continue
        w, cats = (scoring.skater, SKATER_CATS) if kind == "skater" else (scoring.goalie, GOALIE_CATS)
        out.append(float(sum(w.get(c, 0) * act.at[pid, c] for c in cats if c in act.columns)))
    return out


def _fp_totals(rows: pd.DataFrame, cats: dict, weights: dict) -> pd.Series:
    if rows.empty:
        return pd.Series(dtype=float)
    parts = [w * rows[cats[c]] for c, w in weights.items() if w and c in cats and cats[c] in rows]
    fp = sum(parts) if parts else pd.Series(0.0, index=rows.index)
    return fp.groupby(rows.player_id).sum()


def _per_team_game(totals: pd.Series, rows: pd.DataFrame, team_games: pd.Series) -> pd.Series:
    """Fantasy points per game his (latest) team played, so part-time players and goalies aren't over-credited."""
    if totals.empty:
        return totals
    team = rows.sort_values("date").groupby("player_id").team_id.last()
    return totals / team.reindex(totals.index).map(team_games).where(lambda x: x > 0)


def _baselines(panels, season, as_of, scoring) -> pd.DataFrame:
    p, g, t = panels["player"], panels["goalie"], panels["team"]
    g = g[g.started.astype(bool)]
    before = lambda d: d[(d.season == season) & (pd.to_datetime(d.date) < pd.Timestamp(as_of))]  # noqa: E731
    prev_season = max([s for s in t.season.unique() if s < season], default=None)
    prev = lambda d: d[d.season == prev_season]  # noqa: E731
    tg_now = before(t).groupby("team_id").game_id.nunique()
    tg_prev = prev(t).groupby("team_id").game_id.nunique()
    pace = pd.concat([_per_team_game(_fp_totals(before(p), SKATER_ACTUAL, scoring.skater), before(p), tg_now),
                      _per_team_game(_fp_totals(before(g), GOALIE_ACTUAL, scoring.goalie), before(g), tg_now)])
    last = pd.concat([_per_team_game(_fp_totals(prev(p), SKATER_ACTUAL, scoring.skater), prev(p), tg_prev),
                      _per_team_game(_fp_totals(prev(g), GOALIE_ACTUAL, scoring.goalie), prev(g), tg_prev)])
    return pd.DataFrame({"pace_pg": pace, "last_pg": last})


def _project(panels, players, careers, constants, schedule, season, as_of, scoring, n_sims, mult) -> pd.DataFrame:
    inp = build_inputs(truncate(panels, season, as_of), players, careers, constants, schedule, NO_ROSTERS, as_of,
                       season, None, [], None, mult)
    sims = simulate(inp, n_sims, 0)
    return summarize(inp, sims, scoring, pd.DataFrame({"player_id": []}))


def careers_before(careers: pd.DataFrame, season: int) -> pd.DataFrame:
    """Pre-NHL history known before the projected season (no later minor-league seasons leak into NHLe peaks)."""
    return careers[careers.season < season] if len(careers) else careers


def _backtest(panels, players, careers, schedule, scoring: Scoring, n_sims: int, seasons: list[int],
              completed: list[int], mult: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for season in seasons:
        known = careers_before(careers, season)
        constants = proj_inputs.constants_from_fit(panels, players, known, [s for s in completed if s != season])
        for cut, as_of in as_of_dates(schedule, season).items():
            proj = _project(panels, players, known, constants, schedule, season, as_of, scoring, n_sims, mult)
            act = _actual(panels, season, as_of).set_index("player_id")
            proj["actual"] = _actual_fp(proj, act, scoring)
            base = _baselines(panels, season, as_of, scoring)
            proj["base_pace"] = proj.player_id.map(base.pace_pg) * proj.games_remaining
            proj["base_last"] = proj.player_id.map(base.last_pg) * proj.games_remaining
            rows.append(proj.assign(season=season, cut=cut)[
                ["season", "cut", "player_id", "position_group", "fp_p10", "fp_p50", "fp_p90", "actual",
                 "base_pace", "base_last"]])
    per = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return per, summarize_backtest(per)


def summarize_backtest(per: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (pos, cut), d in per.groupby(["position_group", "cut"]):
        inside = (d.actual >= d.fp_p10) & (d.actual <= d.fp_p90)
        both = d.dropna(subset=["base_pace", "base_last"])
        top = d.nlargest(TOP.get(pos, 300), "fp_p50")
        rank = top[["fp_p50", "actual"]].rank().corr().iloc[0, 1] if len(top) > 2 else np.nan
        out.append({"position_group": pos, "cut": cut, "n": len(d), "coverage_10_90": inside.mean(),
                    "below_p10": (d.actual < d.fp_p10).mean(), "above_p90": (d.actual > d.fp_p90).mean(),
                    "mae_model": (both.fp_p50 - both.actual).abs().mean(),
                    "mae_pace": (both.base_pace - both.actual).abs().mean(),
                    "mae_last": (both.base_last - both.actual).abs().mean(), "spearman_top": rank})
    return pd.DataFrame(out)


def fit_var_multiplier(per_by_mult: dict[float, pd.DataFrame]) -> pd.DataFrame:
    """Per position group: keep 1.0 if raw coverage is in band; else the grid value closest to 80% coverage, chosen
    by nested leave-one-season-out (reported coverage is each held-out season scored with a multiplier chosen
    without it)."""
    def cov(df):
        return ((df.actual >= df.fp_p10) & (df.actual <= df.fp_p90)).mean()
    base = per_by_mult[1.0]
    out = []
    for pos in sorted(base.position_group.unique()):
        raw = cov(base[base.position_group == pos])
        if BAND[0] <= raw <= BAND[1] or len(per_by_mult) == 1:
            out.append({"position_group": pos, "multiplier": 1.0, "raw_coverage": raw, "nested_coverage": raw,
                        "note": "in band" if BAND[0] <= raw <= BAND[1] else "not searched"})
            continue
        seasons = sorted(base.season.unique())
        held = []
        for h in seasons:
            best = min(per_by_mult, key=lambda m: abs(cov(per_by_mult[m][(per_by_mult[m].position_group == pos)
                                                                          & (per_by_mult[m].season != h)]) - TARGET))
            d = per_by_mult[best]
            held.append(d[(d.position_group == pos) & (d.season == h)])
        chosen = min(per_by_mult, key=lambda m: abs(cov(per_by_mult[m][per_by_mult[m].position_group == pos]) - TARGET))
        nested = cov(pd.concat(held))
        if abs(nested - TARGET) >= abs(raw - TARGET):  # held-out seasons don't get closer to 80%: keep 1.0
            out.append({"position_group": pos, "multiplier": 1.0, "raw_coverage": raw, "nested_coverage": nested,
                        "note": "widening does not help"})
            continue
        edge = chosen == max(per_by_mult)
        out.append({"position_group": pos, "multiplier": chosen, "raw_coverage": raw, "nested_coverage": nested,
                    "note": "fitted (grid edge: optimum may be higher)" if edge else "fitted"})
    return pd.DataFrame(out)


def _table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_none_\n"
    df = df.round(3)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(index=False))


def backtest(db_path: Path, scoring_path: Path, n_sims: int, out_dir: Path, today: date) -> pd.DataFrame:
    scoring = load_scoring(scoring_path)
    with duckdb.connect(str(db_path)) as con:
        panels = {"player": player_game_panel(con), "goalie": goalie_game_panel(con), "team": team_game_panel(con)}
        players = con.execute("SELECT * FROM players").df()
        careers = con.execute("SELECT * FROM career_seasons").df()
        schedule = con.execute("SELECT * FROM schedule").df()
        completed = completed_seasons(con.execute(
            "SELECT season, game_type, date, home_id, away_id, home_score, away_score FROM games").df(), today)
        seasons = completed[1:]
        per1, summary = _backtest(panels, players, careers, schedule, scoring, n_sims, seasons, completed)
        by_mult = {1.0: per1}
        raw = summary.groupby("position_group").apply(lambda d: np.average(d.coverage_10_90, weights=d.n),
                                                      include_groups=False)
        if not raw.between(*BAND).all():
            for m in GRID[1:]:
                by_mult[m], _ = _backtest(panels, players, careers, schedule, scoring, n_sims, seasons, completed,
                                          {"F": m, "D": m, "G": m})
        calib = fit_var_multiplier(by_mult)
        applied = pd.concat([by_mult[m][by_mult[m].position_group == pos]
                             for pos, m in zip(calib.position_group, calib.multiplier)], ignore_index=True)
        summary_applied = summarize_backtest(applied)
        for name, df in (("projection_backtest", summary), ("projection_calibration", calib)):
            con.register("_df", df)
            con.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM _df')
            con.unregister("_df")
    text = (f"# Projection backtest (scoring {scoring.digest}, {n_sims} sims, seasons {seasons})\n\n"
            "coverage_10_90: share of actual rest-of-season fantasy points inside the projected 10-90 range "
            f"(target {BAND[0]:.0%}-{BAND[1]:.0%}). MAE: median vs actual, against pace and last-season baselines.\n\n"
            f"## Summary (variance multiplier 1.0)\n\n{_table(summary)}\n## Calibration\n\n{_table(calib)}\n"
            f"## Summary at the applied multipliers (what fhdb project uses)\n\n{_table(summary_applied)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "projection-backtest.md").write_text(text, encoding="utf-8")
    return summary
