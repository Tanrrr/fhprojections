"""`fhdb xg-report`: our xG vs MoneyPuck on matched shots, overall and by slice, with game-bootstrap CIs."""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from fhdb.xg_arena import MIN_RINK_SHOTS
from fhdb.xg_model import XgError

N_BOOT, SEED = 1000, 0
DISAGREE = 0.10
DRIFT_FLAG = 0.03
TOP_N = 50
EPS = 1e-6

MATCHED_SQL = """
SELECT x.*, c.mp_xg, c.is_goal, c.shooter_id, c.type, c.game_seconds,
       m.shotType AS mp_type, m.shotDistance AS mp_distance, m.shotRebound AS mp_reb, m.shotRush AS mp_rsh,
       trim(coalesce(p.first_name, '') || ' ' || coalesce(p.last_name, '')) AS shooter
FROM xg_shots x
JOIN shot_compare c USING (game_id, event_id)
JOIN moneypuck_shots m ON m.nhl_game_id = c.game_id AND m.shotID = c.mp_shot_id  -- shotID restarts in playoffs
LEFT JOIN players p ON p.player_id = c.shooter_id
WHERE c.matched AND c.mp_xg IS NOT NULL
"""


def metrics(y, p) -> dict:
    y, p = np.asarray(y, dtype=float), np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    ranks = pd.Series(p).rank().to_numpy()
    n1, n0 = y.sum(), len(y) - y.sum()
    auc = (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else float("nan")
    return {"log_loss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), "auc": float(auc),
            "brier": float(((p - y) ** 2).mean()), "n": int(len(y))}


def slice_table(df: pd.DataFrame, col: str, ours: str = "xg", theirs: str = "mp_xg",
                n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """goals / Σxg per slice for both models; 95% CIs from resampling whole games."""
    d = df[df[col].notna()]
    games, g_idx = np.unique(d["game_id"].to_numpy(), return_inverse=True)
    labels, s_idx = np.unique(d[col].astype(str).to_numpy(), return_inverse=True)
    shape = (len(games), len(labels))

    def matrix(values):
        m = np.zeros(shape)
        np.add.at(m, (g_idx, s_idx), values)
        return m

    goals, xo, xt, n = (matrix(d["is_goal"].to_numpy(dtype=float)), matrix(d[ours].to_numpy(dtype=float)),
                        matrix(d[theirs].to_numpy(dtype=float)), matrix(np.ones(len(d))))
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(games), np.full(len(games), 1 / len(games)), size=n_boot)  # B x games
    bg, bo, bt = counts @ goals, counts @ xo, counts @ xt
    with np.errstate(divide="ignore", invalid="ignore"):
        ro, rt = bg / bo, bg / bt
    out = pd.DataFrame({"slice": labels, "shots": n.sum(0).astype(int), "goals": goals.sum(0).astype(int),
                        "ours": xo.sum(0), "theirs": xt.sum(0)})
    out["ratio_ours"], out["ratio_theirs"] = out["goals"] / out["ours"], out["goals"] / out["theirs"]
    out["ratio_ours_lo"], out["ratio_ours_hi"] = np.nanpercentile(ro, 2.5, 0), np.nanpercentile(ro, 97.5, 0)
    out["ratio_theirs_lo"], out["ratio_theirs_hi"] = np.nanpercentile(rt, 2.5, 0), np.nanpercentile(rt, 97.5, 0)
    return out


def _flags(t: pd.DataFrame) -> pd.DataFrame:
    gap = (t["ours"] / t["theirs"] - 1).abs() > DISAGREE
    apart = (t["ratio_ours_lo"] > t["ratio_theirs_hi"]) | (t["ratio_theirs_lo"] > t["ratio_ours_hi"])
    hit = t[gap & apart].copy()
    hit["moneypuck"] = np.where(hit["theirs"] > hit["ours"], "over", "under")
    return hit


def disagreements(tables: dict[str, pd.DataFrame], pairs: dict[str, str] | None = None) -> pd.DataFrame:
    """Flag slices; `robust` = the same slice is flagged in the same direction when shots are binned by the
    other model's own measurement (binning on one model's covariate alone favours that model)."""
    pairs = pairs or {}
    twin = {**pairs, **{v: k for k, v in pairs.items()}}
    flags = {name: _flags(t) for name, t in tables.items()}
    rows = []
    for name, hit in flags.items():
        other = flags.get(twin.get(name)) if twin.get(name) in flags else None
        if other is None:
            robust = ["n/a"] * len(hit)
        else:
            seen = set(zip(other["slice"], other["moneypuck"]))
            robust = ["yes" if (s, d) in seen else "no" for s, d in zip(hit["slice"], hit["moneypuck"])]
        rows.append(hit.assign(table=name, robust=robust))
    cols = ["table", "slice", "shots", "goals", "ours", "theirs", "ratio_ours", "ratio_theirs", "moneypuck", "robust"]
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return out[cols] if not out.empty else pd.DataFrame(columns=cols)


def _band(s: pd.Series, edges: list[float], labels: list[str]) -> pd.Series:
    return pd.cut(s, edges, labels=labels, right=False).astype(object)


def _strength_group(df: pd.DataFrame) -> pd.Series:
    parts = df["strength"].str.split("v", expand=True)
    f, a = pd.to_numeric(parts[0], errors="coerce"), pd.to_numeric(parts[1], errors="coerce")
    g = np.select([df["empty_net"] == 1, df["strength"] == "5v5", f > a, f < a], ["EN", "5v5", "PP", "SH"], "other")
    return pd.Series(g, index=df.index)


def add_slices(df: pd.DataFrame) -> pd.DataFrame:
    inf = float("inf")
    return df.assign(
        distance_band=_band(df["distance_adj"], [0, 10, 20, 30, 45, inf], ["0-10", "10-20", "20-30", "30-45", "45+"]),
        angle_band=_band(df["angle"], [0, 15, 30, 45, inf], ["0-15", "15-30", "30-45", "45+"]),
        lateral_band=_band(df["lateral"], [0, 10, 30, inf], ["0-10", "10-30", "30+"]),
        rebound=df["is_rebound"].map({1.0: "rebound", 0.0: "not"}),
        rush=df["is_rush"].map({1.0: "rush", 0.0: "not"}),
        wing=df["off_wing"].map({1.0: "off wing", 0.0: "strong side"}),
        strength_group=_strength_group(df),
        period_group=df["period"].clip(upper=4).map({1: "1", 2: "2", 3: "3", 4: "OT"}),
    )


MP_TYPES = {"WRIST": "wrist", "SNAP": "snap", "SLAP": "slap", "BACK": "backhand", "TIP": "tip-in",
            "DEFL": "deflected", "WRAP": "wrap-around"}
PAIRS = {"shot_type": "mp_shot_type", "distance_band": "mp_distance_band", "rebound": "mp_rebound", "rush": "mp_rush"}


def add_mp_slices(df: pd.DataFrame) -> pd.DataFrame:
    """The same slices measured by MoneyPuck's own fields."""
    inf = float("inf")
    return df.assign(
        mp_shot_type=df["mp_type"].map(MP_TYPES),
        mp_distance_band=_band(df["mp_distance"], [0, 10, 20, 30, 45, inf], ["0-10", "10-20", "20-30", "30-45", "45+"]),
        mp_rebound=df["mp_reb"].map({1: "rebound", 0: "not"}),
        mp_rush=df["mp_rsh"].map({1: "rush", 0: "not"}),
    )


SLICES = ["shot_type", "distance_band", "angle_band", "rebound", "rush", "wing", "strength_group", "lateral_band",
          "score_capped", "period_group"]


def _table(df: pd.DataFrame, floats: int = 3) -> str:
    if df.empty:
        return "_none_\n"
    df = df.round(floats)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(index=False))


def _metric_rows(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, d in [*((str(s), g) for s, g in m.groupby("season")), ("pooled", m)]:
        for en_label, dd in (("all", d), ("no EN", d[d["empty_net"] != 1])):
            o, t = metrics(dd["is_goal"], dd["xg"]), metrics(dd["is_goal"], dd["mp_xg"])
            rows.append({"season": label, "shots": en_label, "n": o["n"], "ll_ours": o["log_loss"],
                         "ll_mp": t["log_loss"], "auc_ours": o["auc"], "auc_mp": t["auc"],
                         "brier_ours": o["brier"], "brier_mp": t["brier"]})
    return pd.DataFrame(rows)


def _calibration(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, col in (("ours", "xg"), ("moneypuck", "mp_xg")):
        bins = pd.qcut(m[col].rank(method="first"), 10, labels=False)
        for b, d in m.groupby(bins):
            rows.append({"model": name, "decile": int(b) + 1, "mean_pred": d[col].mean(), "observed": d["is_goal"].mean()})
    return pd.DataFrame(rows)


def write_report(db_path: Path, out: Path) -> None:
    with duckdb.connect(str(db_path), read_only=True) as con:
        tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
        if "xg_shots" not in tables:
            raise XgError("run fhdb xg first")
        version = con.execute("SELECT any_value(model_version) FROM xg_shots").fetchone()[0]
        drift = con.execute("SELECT * FROM xg_drift ORDER BY season").df()
        arena = con.execute(f"SELECT * FROM arena_adjust WHERE n >= {MIN_RINK_SHOTS} "
                            "ORDER BY abs(median_shift_ft) DESC LIMIT 10").df()
        matched = con.execute(MATCHED_SQL).df() if "moneypuck_shots" in tables else pd.DataFrame()

    drift["xg_cal_vs_goals"] = drift["sum_xg_cal"] / drift["goals"] - 1
    drift["flag"] = np.where(drift["xg_cal_vs_goals"].abs() > DRIFT_FLAG, "FLAG", "")
    parts = [f"# xG model report (model {version})\n",
             "\n## 1. Season drift (Σxg vs goals; xg_cal shifted by the prior completed season's drift)\n", _table(drift),
             "\n## 2. Arena adjustment (largest median distance shifts, ft)\n", _table(arena)]
    if matched.empty:
        parts.append("\n## 3-7. MoneyPuck comparison\n_no MoneyPuck data_\n")
    else:
        m = add_mp_slices(add_slices(matched))
        slice_tables = {c: slice_table(m, c) for c in [*SLICES, *PAIRS.values()]}
        dis = disagreements(slice_tables, PAIRS)
        top = m.assign(diff=(m["xg"] - m["mp_xg"]).abs()).nlargest(TOP_N, "diff")[
            ["game_id", "period", "game_seconds", "shooter", "type", "shot_type", "distance_adj", "angle", "xg", "mp_xg"]]
        parts += ["\n## 3. Overall (matched shots; log loss/Brier lower is better, AUC higher)\n", _table(_metric_rows(m), 4),
                  "\n## 4. Calibration (deciles of each model's own prediction)\n", _table(_calibration(m), 4),
                  "\n## 5. Slices (ratio = goals / Σxg; 1.0 = calibrated; 95% CI by game bootstrap)\n"]
        for name, t in slice_tables.items():
            parts += [f"\n### {name}\n", _table(t)]
        parts += [f"\n## 6. Disagreements (Σxg differs > {DISAGREE:.0%} and CIs don't overlap)\n",
                  "`moneypuck = over` means MoneyPuck expects more goals than ours in that slice. `robust = yes`: also "
                  "flagged, same direction, when shots are binned by MoneyPuck's own measurement (`mp_*` tables); "
                  "`no` may be an artefact of binning on our covariates; `n/a`: no MoneyPuck counterpart.\n\n",
                  _table(dis),
                  f"\n## 7. Top {TOP_N} single-shot disagreements\n", _table(top)]
    parts.append("\n## Caveat\nMoneyPuck's historical xG may be in-sample (their model may have trained on these seasons); "
                 "ours is strictly out of sample, so comparisons are conservative in MoneyPuck's favour. "
                 "MoneyPuck's per-shot xGoal is raw: their flurry discount is applied only to team/player totals, "
                 "so rebound-slice gaps partly reflect that (ours is compared raw too; our flurry discount "
                 "removes ~10% of rebound xG).\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(parts), encoding="utf-8")
