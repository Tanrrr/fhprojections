import numpy as np

from fhdb.proj_output import fantasy_points, summarize
from fhdb.proj_sim import simulate
from tests.proj_synth import example_scoring, fixed_inputs, fixed_to_date


def test_rescoring_changes_ranks_without_resimulating():
    sims = {"G": np.array([[10.0] * 5, [2.0] * 5]), "HIT": np.array([[0.0] * 5, [100.0] * 5])}
    goals_league = fantasy_points(sims, {"G": 3, "HIT": 0}, ("G", "HIT"))
    hits_league = fantasy_points(sims, {"G": 3, "HIT": 0.5}, ("G", "HIT"))
    assert goals_league[0].mean() > goals_league[1].mean() and hits_league[1].mean() > hits_league[0].mean()


def test_no_games_left():
    inp = fixed_inputs(n_games=0)
    df = summarize(inp, simulate(inp, 100), example_scoring(), to_date=fixed_to_date(inp))
    assert (df.exp_games == 0).all() and np.allclose(df.full_p50, df.fp_to_date) and (df.fp_to_date > 0).all()


def test_to_date_stats_on_real_tables(tmp_path):
    from datetime import date

    import duckdb

    from fhdb.proj_output import to_date_stats
    from tests.study_helpers import fixture_db
    con = duckdb.connect(str(fixture_db(tmp_path, [2023020007])), read_only=True)
    td = to_date_stats(con, 20232024, date(2024, 6, 1))
    assert td.G.sum() == con.execute("SELECT sum(goals) FROM player_games").fetchone()[0]
    assert td.W.sum() == 1


def test_rescore_refuses_a_changed_end_date(tmp_path):
    import duckdb
    import pytest

    from fhdb import project
    from fhdb.proj_config import ConfigError
    db = tmp_path / "d.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE projection_meta AS SELECT 0 AS row, 'skater' AS kind, 1 AS player_id, 1 AS team_id, "
                    "'F' AS position_group, '' AS note, 10 AS games_remaining, DATE '2026-11-15' AS as_of, "
                    "20262027 AS season, DATE '2027-04-10' AS end_date")
    np.savez_compressed(tmp_path / project.SIMS_FILE, G=np.zeros((1, 5), dtype=np.float32))
    f = tmp_path / "s.toml"
    f.write_text('end_date = "2027-03-28"\n[skater]\nG = 3\n')
    with pytest.raises(ConfigError, match="end_date"):
        project.rescore(db, f, tmp_path)
