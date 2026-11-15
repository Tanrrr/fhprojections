import duckdb

from fhdb.study_data import goalie_game_panel, player_game_panel, team_game_panel
from tests.study_helpers import fixture_db


def test_panels_from_real_game(tmp_path):
    con = duckdb.connect(str(fixture_db(tmp_path, [2023020007])), read_only=True)
    p = player_game_panel(con)
    pg = con.execute("SELECT count(*), sum(goals), sum(sog) FROM player_games").fetchone()
    assert (len(p), p.goals.sum(), p.sog.sum()) == pg
    assert (p.points == p.goals + p.a1 + p.a2).all()
    scorers = p[p.goals > 0]
    assert (scorers.onice_gf >= scorers.goals).all()
    assert (p.team_pp_min > 0).any() and (p.toi_pp_min <= p.team_pp_min * 5 + 1e-9).all()
    assert p.takeaways.sum() > 0 and p.giveaways.sum() > 0
    g = goalie_game_panel(con)
    assert g.groupby("team_id").started.sum().tolist() == [1, 1]
    assert len(team_game_panel(con)) == 2
