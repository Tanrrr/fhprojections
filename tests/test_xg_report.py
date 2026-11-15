import duckdb
import numpy as np
import pandas as pd
import pytest

from fhdb.xg_model import XgError
from fhdb.xg_report import disagreements, metrics, slice_table, write_report


def _matched(n_games: int) -> pd.DataFrame:
    """Goals drawn from xg; MoneyPuck agrees except it doubles tip-ins."""
    rng = np.random.default_rng(0)
    n = n_games * 40
    kind = rng.choice(["wrist", "snap", "tip-in"], n)
    xg = rng.uniform(0.02, 0.2, n)
    return pd.DataFrame({"game_id": np.repeat(np.arange(n_games), 40), "shot_type": kind, "xg": xg,
                         "mp_xg": np.where(kind == "tip-in", 2 * xg, xg), "is_goal": rng.random(n) < xg})


def test_flags_only_the_misjudged_slice():
    df = _matched(n_games=300)
    d = disagreements({"shot_type": slice_table(df, "shot_type")})
    assert list(d.slice) == ["tip-in"]


def test_identical_models_no_disagreement():
    df = _matched(n_games=300).assign(mp_xg=lambda f: f.xg)
    assert disagreements({"shot_type": slice_table(df, "shot_type")}).empty


def test_metrics_perfect_ranking():
    m = metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["auc"] == 1.0 and m["n"] == 4 and m["brier"] < 0.05


def test_report_without_xg_tables(tmp_path):
    db = tmp_path / "e.duckdb"
    duckdb.connect(str(db)).close()
    with pytest.raises(XgError, match="run fhdb xg first"):
        write_report(db, tmp_path / "r.md")


def _flagged(slice_: str, ours: float, theirs: float) -> pd.DataFrame:
    """A one-row slice table whose CIs are tight, so only the size of the gap decides."""
    return pd.DataFrame({"slice": [slice_], "shots": [1000], "goals": [100], "ours": [ours], "theirs": [theirs],
                         "ratio_ours": [100 / ours], "ratio_ours_lo": [100 / ours - 0.01], "ratio_ours_hi": [100 / ours + 0.01],
                         "ratio_theirs": [100 / theirs], "ratio_theirs_lo": [100 / theirs - 0.01],
                         "ratio_theirs_hi": [100 / theirs + 0.01]})


def test_robust_requires_both_binnings():
    pairs = {"shot_type": "mp_shot_type"}
    both = disagreements({"shot_type": _flagged("tip-in", 100, 150), "mp_shot_type": _flagged("tip-in", 100, 140)}, pairs)
    assert set(both.robust) == {"yes"}
    one = disagreements({"shot_type": _flagged("tip-in", 100, 150), "mp_shot_type": _flagged("tip-in", 100, 102)}, pairs)
    assert list(one.robust) == ["no"]
    flipped = disagreements({"shot_type": _flagged("tip-in", 100, 150), "mp_shot_type": _flagged("tip-in", 150, 100)}, pairs)
    assert set(flipped.robust) == {"no"}
    solo = disagreements({"angle_band": _flagged("0-15", 100, 150)}, pairs)
    assert list(solo.robust) == ["n/a"]
