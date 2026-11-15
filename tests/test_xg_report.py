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
