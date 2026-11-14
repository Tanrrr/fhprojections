from datetime import date

from fhdb import cache
from fhdb.fetch import GameRef, games_to_fetch


def test_games_to_fetch_rule(tmp_path):
    today = date(2026, 11, 14)
    old_cached = GameRef(1, 20262027, 2, date(2026, 10, 1), True)
    recent_cached = GameRef(2, 20262027, 2, date(2026, 11, 5), True)
    old_no_shifts = GameRef(3, 20262027, 2, date(2026, 10, 2), True)
    not_final = GameRef(4, 20262027, 2, date(2026, 11, 14), False)
    for g in (old_cached, recent_cached):
        for k in ("pbp", "boxscore"):
            cache.write_version(tmp_path, f"20262027/{g.game_id}/{k}", {"x": 1}, "20261101T000000")
        cache.write_version(tmp_path, f"20262027/{g.game_id}/shifts", {"data": [1]}, "20261101T000000")
    for k in ("pbp", "boxscore"):
        cache.write_version(tmp_path, f"20262027/3/{k}", {"x": 1}, "20261101T000000")
    cache.write_version(tmp_path, "20262027/3/shifts", {"data": []}, "20261101T000000")
    refs = [old_cached, recent_cached, old_no_shifts, not_final]
    got = {g.game_id for g in games_to_fetch(refs, tmp_path, today, 20262027)}
    assert got == {2, 3}


def test_uncached_final_game_is_fetched(tmp_path):
    g = GameRef(5, 20102011, 2, date(2010, 10, 7), True)
    assert games_to_fetch([g], tmp_path, date(2026, 11, 14), 20262027) == [g]
