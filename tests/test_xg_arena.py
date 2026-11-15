import numpy as np

from fhdb.xg_arena import NET_X, arena_adjust
from tests.xg_synth import make_shots


def test_biased_rink_is_pulled_back():
    shots, _ = make_shots([20232024], games_per_season=400)
    biased = shots.assign(distance=np.where(shots.home_id == 1, shots.distance + 5, shots.distance))
    out, table = arena_adjust(biased)
    row = table[(table.home_id == 1)].iloc[0]
    assert -6 < row.median_shift_ft < -4
    # the biased rink is a third of each other rink's reference in a 4-rink league: expect ~5/3 ft drift
    assert abs(table[table.home_id != 1].median_shift_ft).max() < 2.2


def test_small_rink_unchanged_and_geometry_consistent():
    shots, _ = make_shots([20232024], games_per_season=8)  # < MIN_RINK_SHOTS per rink
    out, _ = arena_adjust(shots)
    assert np.allclose(out.distance_adj, out.distance, equal_nan=True)
    ok = out.distance_adj.notna()
    assert np.allclose(np.hypot(NET_X - out.x_adj[ok], out.y_adj[ok]), out.distance_adj[ok])
    assert (np.sign(out.y_adj[ok]) == np.sign(out.y[ok])).all()
