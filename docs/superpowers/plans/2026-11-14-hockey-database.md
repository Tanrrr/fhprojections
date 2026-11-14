# Hockey Event & Player-Game Database Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A rebuildable local DuckDB database of every NHL event, shot, shift, player-game and goalie-game since 2010-11 from the public NHL API, plus MoneyPuck's shots for comparison.

**Architecture:** `fetch` downloads raw JSON into a versioned, append-only on-disk cache. `build` turns the cache into DuckDB tables, one season at a time, using pure per-game parse functions (dict in, list of row-dicts out). `validate` reconciles the results with official NHL totals and MoneyPuck, and writes a coverage report.

**Tech Stack:** Python 3.11+, `requests`, `duckdb`, `pandas`, `pytest`. CLI uses `argparse`.

**Spec:** `docs/superpowers/specs/2026-11-14-hockey-database-design.md`

## Global Constraints

- Free public sources only: `api-web.nhle.com`, `api.nhle.com/stats/rest`, MoneyPuck shot CSVs.
- Throttle to ~1 request/sec, retry with exponential backoff (on 429/5xx, 5 attempts).
- Raw cache path: `data/raw/{season}/{game_id}/{kind}.{fetched_at}.json.gz` (kind ∈ pbp, shifts, boxscore). Never overwrite. Write a new version only if the content changed. Readers use the latest version.
- Re-fetch window: every game from the last **14 days**, plus every current-season game still missing shifts.
- Seasons from **2010-11** (`20102011`). Game types 2 (regular) and 3 (playoffs) only. Playoffs flagged via `game_type`.
- Every table must rebuild from the cache with no network calls.
- Missing shifts mean on-ice fields stay NULL and the game appears in the coverage report. Never estimate them.
- Our `shots` table comes only from NHL data. MoneyPuck values exist only in `moneypuck_shots` / `shot_compare`.
- Shootout events are kept in `events` with `is_shootout = true` and excluded from `shots`.
- Owner preference: minimal unit tests. Fixture-based invariant tests plus `validate` are the test suite.

## Review Focus

1. **Shift boundary at goals/faceoffs:** the players whose shift ends exactly at a goal must count as on-ice for it, and the players starting at a faceoff second must count for the faceoff. → test in Task 4.
2. **Pulled goalie / delayed penalty (situationCode like `0651`):** a 6v5 with an empty net is not a power play. → test in Task 3.
3. **Missing `homeTeamDefendingSide` in older seasons:** coordinates must still normalize, inferred per period. → test in Task 3 (2010-11 fixture).
4. **Re-fetch with unchanged content:** must not pile up duplicate versions, and must never overwrite. → test in Task 1.
5. **Blocked-shot ownership:** `eventOwnerTeamId` may be the blocking team. The shooter's team must come from `shootingPlayerId` via `rosterSpots`. → test in Task 6.

---

## File Structure

```
pyproject.toml
fhdb/
  __init__.py
  http.py          # throttled GET with retry
  cache.py         # versioned raw cache read/write
  endpoints.py     # URL builders (the only place URLs live)
  fetch.py         # season game list, fetch game, re-fetch rule
  events.py        # pbp -> events rows (coords, game_seconds, strength, score)
  shifts.py        # shifts rows, on-ice lookup, TOI splits
  players.py       # player landing -> players rows
  games.py         # player_games, goalie_games, linemates
  shots.py         # events -> shots rows
  moneypuck.py     # MoneyPuck download/import + shot_compare
  build.py         # cache -> DuckDB
  validate.py      # reconciliation + coverage report
  cli.py           # fhdb fetch|build|validate
tests/
  fixtures/{game_id}/{pbp,shifts,boxscore}.json.gz   # 2 real games
  test_cache.py
  test_events.py
  test_shifts.py
  test_shots.py
data/              # gitignored
```

---

### Task 1: Project setup, HTTP client, versioned cache, endpoint probe

**Files:**
- Create: `pyproject.toml`, `.gitignore` (`data/`, `__pycache__/`, `.venv/`), `fhdb/__init__.py`, `fhdb/http.py`, `fhdb/cache.py`, `fhdb/endpoints.py`
- Create: `tests/test_cache.py`, `tests/fixtures/…`

**Interfaces:**
- Produces:
  - `http.get_json(url: str) -> dict`: throttled to ≥1.0 s between calls (module-level last-call timestamp), retries 5× with backoff on 429/5xx/connection errors, raises `RuntimeError` with the URL afterwards.
  - `cache.write_version(root: Path, rel: str, data: dict, fetched_at: str) -> Path | None`: `rel` like `"20232024/2023020001/pbp"`. Writes `{rel}.{fetched_at}.json.gz` unless the latest version's canonical JSON (`json.dumps(sort_keys=True)`) is identical, in which case it returns None.
  - `cache.read_latest(root: Path, rel: str) -> dict | None`
  - `cache.has(root: Path, rel: str) -> bool`
  - `endpoints.pbp(game_id) / shifts(game_id) / boxscore(game_id) / player_landing(player_id) / season_games(season) -> str`
  - `fetched_at` format: `%Y%m%dT%H%M%S` (UTC). It sorts lexically, so "latest" is the max filename.

- [ ] **Step 1:** `git init`, create `pyproject.toml` (package `fhdb`, deps above, script `fhdb = "fhdb.cli:main"`), and `.gitignore`. Create a venv and run `pip install -e .`.
- [ ] **Step 2: Write the failing cache test**

```python
def test_unchanged_content_does_not_create_version(tmp_path):
    assert cache.write_version(tmp_path, "s/g/pbp", {"a": 1}, "20261101T000000") is not None
    assert cache.write_version(tmp_path, "s/g/pbp", {"a": 1}, "20261102T000000") is None
    assert len(list(tmp_path.glob("s/g/pbp.*.json.gz"))) == 1

def test_changed_content_adds_version_and_latest_wins(tmp_path):
    cache.write_version(tmp_path, "s/g/pbp", {"a": 1}, "20261101T000000")
    cache.write_version(tmp_path, "s/g/pbp", {"a": 2}, "20261102T000000")
    assert len(list(tmp_path.glob("s/g/pbp.*.json.gz"))) == 2
    assert cache.read_latest(tmp_path, "s/g/pbp") == {"a": 2}

def test_missing_returns_none(tmp_path):
    assert cache.read_latest(tmp_path, "s/g/pbp") is None
```

- [ ] **Step 3:** Run `pytest tests/test_cache.py -v` and confirm it fails (module missing).
- [ ] **Step 4:** Implement `http.py`, `cache.py` and `endpoints.py`. Endpoints to confirm by probing:
  - pbp `https://api-web.nhle.com/v1/gamecenter/{id}/play-by-play`
  - boxscore `https://api-web.nhle.com/v1/gamecenter/{id}/boxscore`
  - shifts `https://api.nhle.com/stats/rest/en/shiftcharts?cayenneExp=gameId={id}`
  - landing `https://api-web.nhle.com/v1/player/{id}/landing`
  - season games: try `https://api.nhle.com/stats/rest/en/game?cayenneExp=season={season}`. If that's unusable, fall back to per-team `https://api-web.nhle.com/v1/club-schedule-season/{TRI}/{season}`.
- [ ] **Step 5:** Run `pytest tests/test_cache.py -v` and expect PASS.
- [ ] **Step 6: Probe and save fixtures.** Write a throwaway script in the scratchpad that fetches pbp/shifts/boxscore for one 2023-24 regular-season game **with a power-play goal and an empty-net goal**, and one 2010-11 regular-season game. Save them to `tests/fixtures/{game_id}/{kind}.json.gz`. Record in `docs/api-notes.md`:
  - Does the 2010-11 pbp have `xCoord`/`yCoord` and `homeTeamDefendingSide`?
  - Does the 2010-11 shifts response have data?
  - For blocked shots, is `eventOwnerTeamId` the blocking team or the shooting team?
  - Do the boxscore skater stats include PP/SH TOI fields?
  - Probe shifts and pbp for one game in each of 2010-11, 2012-13, 2015-16 and 2019-20, and write down the first season with usable shifts and coordinates.
- [ ] **Step 7: Commit:** `git add -A && git commit -m "chore: project setup, http client, versioned cache, fixtures"`

---

### Task 2: Game list and `fetch` command

**Files:**
- Create: `fhdb/fetch.py`, `fhdb/cli.py`, `tests/test_fetch.py`

**Interfaces:**
- Consumes: `http.get_json`, `cache.*`, `endpoints.*`
- Produces:
  - `@dataclass(frozen=True) GameRef(game_id: int, season: int, game_type: int, date: date, final: bool)`
  - `fetch.list_season_games(season: int) -> list[GameRef]`: only `game_type in (2, 3)`.
  - `fetch.games_to_fetch(refs: list[GameRef], root: Path, today: date, current_season: int) -> list[GameRef]`: final games that are not cached, **or** have `date >= today - 14 days`, **or** are in `current_season` and have no cached shifts with `data` non-empty.
  - `fetch.fetch_game(ref: GameRef, root: Path, fetched_at: str) -> None`: writes pbp, shifts and boxscore via `write_version`.
  - `fetch.fetch_players(player_ids: set[int], root: Path, fetched_at: str) -> None`: landing pages at `players/{id}/landing`. Fetches only ids not already cached, plus everyone in `current_season`, once per run.
  - CLI: `fhdb fetch --season 20232024`, `fhdb fetch --since-last` (current season), `fhdb fetch --all` (20102011 → current), `--root data/raw` (default).

- [ ] **Step 1:** Implement `fetch.py` and `cli.py`. A `games_to_fetch` rule bug would cause either silent staleness or a full re-download each day, so add one test:

```python
def test_games_to_fetch_rule(tmp_path):
    today = date(2026, 11, 14)
    old_cached = GameRef(1, 20262027, 2, date(2026, 10, 1), True)
    recent_cached = GameRef(2, 20262027, 2, date(2026, 11, 5), True)
    old_no_shifts = GameRef(3, 20262027, 2, date(2026, 10, 2), True)
    not_final = GameRef(4, 20262027, 2, date(2026, 11, 14), False)
    for g in (old_cached, recent_cached):
        for k in ("pbp", "boxscore"): cache.write_version(tmp_path, f"20262027/{g.game_id}/{k}", {"x": 1}, "20261101T000000")
        cache.write_version(tmp_path, f"20262027/{g.game_id}/shifts", {"data": [1]}, "20261101T000000")
    for k in ("pbp", "boxscore"): cache.write_version(tmp_path, f"20262027/3/{k}", {"x": 1}, "20261101T000000")
    cache.write_version(tmp_path, "20262027/3/shifts", {"data": []}, "20261101T000000")
    got = {g.game_id for g in games_to_fetch([old_cached, recent_cached, old_no_shifts, not_final], tmp_path, today, 20262027)}
    assert got == {2, 3}
```

- [ ] **Step 2:** Run `pytest tests/test_fetch.py -v` and expect PASS.
- [ ] **Step 3:** Run `fhdb fetch --season 20232024` and expect about 1,400 game folders under `data/raw/20232024`. A second immediate run should write no new files except within the 14-day window.
- [ ] **Step 4: Commit:** `feat: fetch season games into versioned cache`

---

### Task 3: Events table

**Files:**
- Create: `fhdb/events.py`, `tests/test_events.py`

**Interfaces:**
- Produces:
  - `events.parse_situation(code: str) -> dict`: `"1551"` → `{"away_goalie": 1, "away_skaters": 5, "home_skaters": 5, "home_goalie": 1}`.
  - `events.strength_for(team_is_home: bool, sit: dict) -> tuple[str, bool, bool]` returns `(label, is_pp, is_sh)`. The label uses raw skater counts from that team's perspective (`"5v4"`). `is_pp`/`is_sh` compare **effective** skaters = `skaters - (1 - goalie)`, so a pulled goalie's extra attacker does not create a PP.
  - `events.parse_events(pbp: dict) -> list[dict]`. Row keys: `game_id, event_id, sort_order, period, period_type, is_shootout, game_seconds, type, event_team_id, x, y, x_raw, y_raw, zone, home_skaters, away_skaters, home_goalie_in, away_goalie_in, home_score_before, away_score_before`, plus player-id columns `shooter_id, scorer_id, assist1_id, assist2_id, goalie_id, blocker_id, hitter_id, hittee_id, fo_winner_id, fo_loser_id, committed_by_id, drawn_by_id`, and `shot_type, penalty_minutes`.
  - `game_seconds = (period - 1) * 1200 + mm*60 + ss` from `timeInPeriod`.
  - **Coordinate normalization:** flip `(x, y) → (-x, -y)` so `event_team_id` attacks +x. Use `homeTeamDefendingSide` where present: `"left"` means home attacks +x. Otherwise infer per (period, team) from the median raw x of that team's shot events: if the median is < 0, that team attacks -x in that period.
  - Score before each event: running count of non-shootout goals, sorted by `sort_order`.

- [ ] **Step 1: Write failing tests** using both fixtures:

```python
def test_situation_parse(): assert parse_situation("1551") == {"away_goalie":1,"away_skaters":5,"home_skaters":5,"home_goalie":1}
def test_pulled_goalie_is_not_pp():
    label, pp, sh = strength_for(False, parse_situation("0651"))
    assert label == "6v5" and not pp and not sh
def test_real_pp(): assert strength_for(True, parse_situation("1451"))[1:] == (True, False)

@pytest.mark.parametrize("game_id", FIXTURE_IDS)
def test_goal_count_matches_boxscore(game_id):
    ev = parse_events(load(game_id, "pbp")); box = load(game_id, "boxscore")
    goals = [e for e in ev if e["type"] == "goal" and not e["is_shootout"]]
    assert len(goals) == box["homeTeam"]["score"] + box["awayTeam"]["score"] - shootout_winner_goal(box)

@pytest.mark.parametrize("game_id", FIXTURE_IDS)
def test_goals_normalized_toward_positive_x(game_id):
    goals = [e for e in parse_events(load(game_id, "pbp")) if e["type"] == "goal" and e["x"] is not None and not e["is_shootout"]]
    assert sum(g["x"] > 0 for g in goals) >= 0.9 * len(goals)
```

  `shootout_winner_goal(box)` returns 1 if the game was decided in a shootout, otherwise 0. The 2010-11 fixture exercises the inferred-direction path if the probe found the field missing.

- [ ] **Step 2:** Run `pytest tests/test_events.py -v` and confirm it fails.
- [ ] **Step 3:** Implement `events.py`.
- [ ] **Step 4:** Run `pytest tests/test_events.py -v` and expect PASS.
- [ ] **Step 5: Commit:** `feat: parse play-by-play into normalized events`

---

### Task 4: Shifts, on-ice lookup, TOI splits

**Files:**
- Create: `fhdb/shifts.py`, `tests/test_shifts.py`

**Interfaces:**
- Consumes: `events.parse_events` rows, `events.parse_situation`
- Produces:
  - `shifts.parse_shifts(shifts_json: dict) -> list[dict]`: keys `game_id, player_id, team_id, period, start_s, end_s` (game seconds). Keeps only real shifts (`typeCode == 517`, or the equivalent the probe found) and drops zero-length shifts.
  - `shifts.on_ice(shift_rows, events_rows, goalie_ids: set[int]) -> list[dict]`: one row per event per player on ice, keys `game_id, event_id, player_id, team_id, is_goalie`. **Boundary rule:** for `type == "faceoff"` a player is on ice if `start_s <= t < end_s`. For every other event it's `start_s < t <= end_s`.
  - `shifts.toi_split(shift_rows, goalie_ids) -> dict[int, dict]`: player_id → `{"toi": s, "toi_ev": s, "toi_pp": s, "toi_sh": s}`. Use a per-second grid over `[start_s, end_s)`. At each second, count each team's skaters and whether its goalie is on. The player's state uses the same effective-skater rule as `events.strength_for`. `toi_ev + toi_pp + toi_sh == toi`.
  - Empty `shifts` data returns `[]` / `{}`. Callers treat that as missing.

- [ ] **Step 1: Write failing tests** on the 2023-24 fixture:

```python
def test_toi_matches_boxscore():
    split = toi_split(parse_shifts(load(G, "shifts")), goalies(G))
    for pid, box_toi in boxscore_skater_toi(load(G, "boxscore")).items():
        assert abs(split[pid]["toi"] - box_toi) <= 3

def test_toi_parts_sum():
    for v in toi_split(parse_shifts(load(G, "shifts")), goalies(G)).values():
        assert v["toi_ev"] + v["toi_pp"] + v["toi_sh"] == v["toi"]

def test_goal_scorer_on_ice_for_own_goal():
    ev = parse_events(load(G, "pbp")); oi = on_ice(parse_shifts(load(G, "shifts")), ev, goalies(G))
    on = {(r["event_id"], r["player_id"]) for r in oi}
    for g in (e for e in ev if e["type"] == "goal" and not e["is_shootout"]):
        assert (g["event_id"], g["scorer_id"]) in on

def test_skater_counts_match_situation():
    # >= 95% of non-shootout events: on-ice skater counts per team equal the situationCode counts
```

- [ ] **Step 2:** Run the tests and confirm they fail. **Step 3:** Implement. **Step 4:** Run and expect PASS.
- [ ] **Step 5: Commit:** `feat: shifts, on-ice lookup and TOI splits`

---

### Task 5: Players, player-games, goalie-games, linemates

**Files:**
- Create: `fhdb/players.py`, `fhdb/games.py`

**Interfaces:**
- Produces:
  - `players.parse_player(landing: dict) -> dict`: keys `player_id, first_name, last_name, birth_date, position, shoots, height_in, weight_lb, draft_year, draft_round, draft_overall`. Draft fields are NULL if undrafted.
  - `players.official_season_totals(landing: dict) -> list[dict]`: NHL-only rows `player_id, season, game_type, gp, goals, assists, shots, toi_s` (`toi_s = avgToi seconds × gp`, None for goalies). Used by `validate`.
  - `games.player_games(game: dict, events_rows, on_ice_rows, toi: dict) -> list[dict]`, where `game = {"game_id","season","game_type","date","home_id","away_id"}`. One row per skater in the boxscore. Keys: `game_id, season, game_type, date, player_id, team_id, opp_id, is_home, position, toi, toi_ev, toi_pp, toi_sh, goals, a1, a2, ppg, ppa, shg, sha, sog, attempts, blocks, hits, pim, fow, fol, plus_minus, linemate1_id, linemate2_id, shifts_missing`.
    - Counts come from `events` (excluding shootout). PP/SH come from the scoring team's `strength_for` at the goal. `sog` = goals + shots-on-goal by the shooter. `attempts` = sog + missed + blocked attempts by the shooter.
    - `plus_minus` and `pim` come from the boxscore.
    - Linemates are the top-2 teammates (any position) by shared seconds when both teams have 5 skaters and both goalies are in. Requires a `toi_split`-style grid: expose `shifts.shared_5v5_seconds(shift_rows, goalie_ids) -> dict[tuple[int,int], int]` in this task.
    - If shifts are missing, the TOI split and linemates are NULL, `toi` comes from the boxscore, and `shifts_missing = true`.
  - `games.goalie_games(game, boxscore) -> list[dict]`: keys `game_id, season, game_type, date, player_id, team_id, toi, shots_against, saves, goals_against, decision, shutout`. `shutout` = the only goalie his team used in the game and `goals_against == 0`.

- [ ] **Step 1:** Implement both modules and `shared_5v5_seconds`.
- [ ] **Step 2: Check against the fixture.** In a scratchpad script, for the 2023-24 fixture, compare `player_games` G, A (a1+a2), SOG, PPG, hits, blocks to the boxscore for every skater. Expected: all equal. Fix any mismatch before committing. (Season-scale checking is in Task 8's `validate`.)
- [ ] **Step 3: Commit:** `feat: players, player-game and goalie-game rows`

---

### Task 6: Shots table

**Files:**
- Create: `fhdb/shots.py`, `tests/test_shots.py`

**Interfaces:**
- Consumes: events rows, `rosterSpots` from pbp, players rows, `events.strength_for`
- Produces: `shots.build_shots(events_rows, roster: dict[int, int], players: dict[int, dict]) -> list[dict]`. `roster` maps player_id → team_id. One row per non-shootout event with `type ∈ {goal, shot-on-goal, missed-shot, blocked-shot}`. Keys:
  - `game_id, event_id, season, game_type, period, game_seconds, type, is_goal, shooter_id, shooter_team_id` (**from `roster[shooter_id]`, never from `eventOwnerTeamId`**), `goalie_id, shot_type, shooter_hand`
  - `x, y`: normalized to the **shooter's** attacking direction. Blocked shots are re-flipped if the event team ≠ the shooter's team. Also `is_block_location` (true for blocked shots).
  - `distance` (feet to `(89, 0)`), `angle` (degrees, `abs(atan2(y, 89 - x))`)
  - `off_wing`: `(hand == "L" and y < 0) or (hand == "R" and y > 0)`
  - `strength, is_pp, is_sh, empty_net` (opponent goalie not in), `score_diff` (shooter team minus opponent, before the event)
  - `prev_type, prev_same_team, prev_x, prev_y` (in the shooter's frame), `prev_dt` (seconds), `prev_dist`: from the previous event in `sort_order` within the same period. NULL if it's the first event of the period.

- [ ] **Step 1: Write failing tests:**

```python
def test_shooter_team_from_roster_for_blocks():
    s = build_shots(ev, roster, players)
    for r in (r for r in s if r["type"] == "blocked-shot"):
        assert r["shooter_team_id"] == roster[r["shooter_id"]]

def test_geometry():
    r = shot_row_at(x=89 - 10, y=10)  # helper builds one event through build_shots
    assert r["distance"] == pytest.approx(14.142, abs=0.01) and r["angle"] == pytest.approx(45.0, abs=0.01)

def test_goals_have_reasonable_distance():
    assert median(r["distance"] for r in build_shots(ev, roster, players) if r["is_goal"]) < 30
```

- [ ] **Step 2:** Run and confirm FAIL. **Step 3:** Implement. **Step 4:** Run and expect PASS.
- [ ] **Step 5: Commit:** `feat: shots table with pre-shot context`

---

### Task 7: MoneyPuck import and comparison

**Files:**
- Create: `fhdb/moneypuck.py`

**Interfaces:**
- Produces:
  - `moneypuck.fetch_season(start_year: int, root: Path, fetched_at: str) -> Path | None`: downloads `https://peter-tanner.com/moneypuck/downloads/shots_{start_year}.zip` (confirm on moneypuck.com/data.htm) into `data/raw/moneypuck/shots_{start_year}.{fetched_at}.zip`. Like the NHL cache, it adds a version only if the bytes changed. The CLI `fetch` calls it for each season requested.
  - `moneypuck.load_season(path: Path) -> pandas.DataFrame`: all columns unchanged, plus `nhl_game_id = season * 1_000_000 + game_id` (verify against one known game).
  - SQL for view `shot_compare`, defined in `build.py`: our unblocked shots (`type != 'blocked-shot'`) left-joined to `moneypuck_shots` on `nhl_game_id`, `period`, `shooterPlayerId = shooter_id`, `abs(time - game_seconds) <= 2`. Picks the nearest match. Columns: ours + `mp_xg`, `mp_x`, `mp_y`, `mp_shot_type`, `matched` bool.

- [ ] **Step 1:** Implement. **Step 2:** Load 2023-24 and check that ≥98% of our unblocked shots match. Note the unmatched examples in `docs/api-notes.md`.
- [ ] **Step 3: Commit:** `feat: MoneyPuck import and shot_compare`

---

### Task 8: `build`, `validate`, full run

**Files:**
- Create: `fhdb/build.py`, `fhdb/validate.py`. Modify `fhdb/cli.py`.

**Interfaces:**
- Produces:
  - `build.build(root: Path, db_path: Path, seasons: list[int] | None = None) -> None`: for each season, read the latest cached files, run Tasks 3–6, and replace that season's rows in tables `games` (from the boxscore: `game_id, season, game_type, date, home_id, away_id, home_score, away_score, went_ot, went_so, venue, shifts_missing`), `events, shifts, event_on_ice, player_games, goalie_games, shots`. Rebuild `players` from all cached landings and `moneypuck_shots` from the latest zips, then create view `shot_compare`. Also create `official_totals` from the landings. Makes no network calls (assert by not importing `http`). A game whose parse raises is logged with its id and recorded in table `build_errors(game_id, stage, error)`, and the build continues.
  - `validate.run(db_path: Path, out: Path, today: date) -> int`: writes `out` (markdown). Returns the count of derivation errors. Sections:
    1. **Official totals:** player-season G, A, SOG, GP must match exactly. TOI is allowed `0.5 * gp + 5` seconds. Each mismatch is labeled `stale (re-fetch window)` if any of that player's games is within 14 days of `today`, otherwise `derivation error`.
    2. **MoneyPuck:** per-game unblocked shot counts. Lists games off by > 2.
    3. **Coordinates:** per season, % of goals with x > 0 (flag < 90%).
    4. **Coverage:** per season, game count, games missing shifts, games missing coordinates, `build_errors` rows.
  - CLI: `fhdb build [--season S] [--db data/fhdb.duckdb]`, `fhdb validate [--out data/validation.md]`. Exit code is non-zero if there are derivation errors.

- [ ] **Step 1:** Implement `build.py`, `validate.py` and the CLI wiring.
- [ ] **Step 2:** Run `fhdb build --season 20232024 && fhdb validate` and expect 0 derivation errors and 0 build_errors. Fix and repeat until that's true.
- [ ] **Step 3:** Run `fhdb fetch --all` (long, a few hours at 1 req/s; run in the background), then `fhdb build`, then `fhdb validate`. Expected: the report exists. Older-season shift/coordinate gaps are listed under coverage, not hidden. Derivation errors are fixed or each one is explained in `docs/api-notes.md`.
- [ ] **Step 4:** Add a README section listing the three commands, the daily routine (`fhdb fetch --since-last && fhdb build --season <current> && fhdb validate`) and the real season coverage found.
- [ ] **Step 5: Commit:** `feat: build and validate commands; full historical load`
