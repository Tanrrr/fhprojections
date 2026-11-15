# ROS Projections Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Simulate every rostered player's rest of season 2,000 times on the real remaining schedule, using the step 3 constants, then report fantasy-point ranges under any points scoring. Include a leak-free backtest that checks those ranges are honest.

**Architecture:**
- **Data:** the daily fetch caches the schedule and current rosters, and the build writes `schedule` and `rosters` tables.
- **Engine, one job per module:**
  - `proj_config`: scoring and overrides
  - `proj_inputs`: per-player posteriors and context, as of a date
  - `proj_sim`: vectorized Monte Carlo
  - `proj_output`: scoring and percentiles
  - `proj_backtest`
- **Orchestration:** `fhdb/project.py` backs `fhdb project` and `fhdb project-backtest`.

**Tech Stack:** Python 3.14 (`tomllib`), DuckDB, pandas, numpy, scipy. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-11-15-ros-projections-design.md`

## Global Constraints

- **New downloads** are limited to:
  - the season game list (already fetched; now cached as `{season}/schedule`)
  - `https://api.nhle.com/stats/rest/en/team` (team id → triCode)
  - `https://api-web.nhle.com/v1/roster/{triCode}/current`
  - These go through `fhdb.http` (1 request/sec). Projection modules must not import `fhdb.http`.
- **Constants** come from the step 3 tables, or from `fhdb.study_validate.fit_constants` in the backtest:
  - `stat_reliability`: mean, K, talent_sd, noise_per_unit, flag
  - `stat_persistence`: rho
  - `age_curve`, `prospect_model`, `league_equivalency`, `rink_bias`, `pp_share_moves`, `goalie_findings`
- **Posterior** of a rate with prior mean m₀ and variance v₀, and observed N over D:
  - `K_eff = npu / v₀`
  - mean = `(N + K_eff·m₀) / (D + K_eff)`
  - var = `npu / (D + K_eff)`
  - rates are drawn from a Gamma with that mean and variance; proportions from a Beta (variance clipped below m(1 − m))
- **Prior:**
  - `m₀ = μ + ρ·(prev_shrunk − μ) + age_delta(age)`
  - `v₀ = σ²·(1 − ρ²·D_prev / (D_prev + K))`
  - With no prior NHL season: m₀ = μ scaled by the NHLe ratio (below), v₀ = σ².
  - ρ is clipped to [0, 1].
- **Fall back to the position mean** with v₀ = σ² and a `note` for stats flagged `no talent signal`, and for `shp`.
- **Breakout (age ≤ 24):**
  - `extra = prospect_model` prediction for `points_pg`, i.e. intercept + Σ coef·term, with terms `nhle_peak` (NaN → 0), `has_nhle`, `log_draft` (undrafted 300) and `current_value`.
  - Each scoring-rate prior mean is multiplied by `1 + extra / prior_points_pg`, clipped to [0.8, 1.5].
- **Talent** is drawn once per (player, simulation).
- **Determinism:** each player's RNG is `np.random.default_rng([seed, player_id])`, so overriding one player never changes another's draws. Default seed 0. Default sims 2000.
- **Scoring categories:**
  - skater: G, A, PTS, PPG, PPA, PPP, SHG, SHA, SHP, SOG, HIT, BLK, PIM, FOW, FOL, PLUSMINUS, TK, GV
  - goalie: W, L, OTL, SV, SA, GA, SO
- **Percentiles:** fantasy points p10, p25, p50, p75, p90; categories mean, p10, p50, p90.
- **Backtest:**
  - as-of points are each team's 20th and 41st game, using the season's date on which the median team reached it
  - target band: 75–85% of actual ROS fantasy points inside p10–p90
  - variance multiplier per F/D/G is fitted by nested leave-one-season-out, only if the raw band misses
- **Runtime:** a full current-season run takes about 3 minutes or less.
- **Tests:** only for important flows (user preference). The plan names them all; add no others.

## Review Focus

1. **A player traded mid-season:**
   - His current team is the team of his most recent game, with the roster as tie-breaker.
   - His to-date stats sum across both teams.
   - His environment ratio uses the new team.
   - Covered by `test_traded_player_projects_on_new_team` (Task 4).
2. **A rostered player with no NHL games and no career rows** (fresh call-up) gets position-mean priors with full variance, is projected, and is noted. Covered by `test_unknown_callup_gets_position_prior` (Task 3).
3. **`as_of` on or after `end_date`, or after the last regular-season game:** zero remaining games, so the projection equals to-date stats, with no crash. Covered by `test_no_games_left` (Task 6).
4. **A team with three rostered goalies, or none in the data:**
   - Start shares within a team sum to 1.
   - A team with no known goalie still simulates opponents' shots and goals, using a league-average replacement goalie who isn't reported.
   - Covered by `test_goalie_shares_sum_to_one_and_replacement` (Task 4).
5. **Overrides:**
   - An ambiguous name raises `ConfigError` listing the matches.
   - An unknown id raises `ConfigError`.
   - `out_until` after `end_date` gives 0 expected games.
   - Covered by `test_override_name_matching` (Task 2) and `test_out_until_zeroes_games` (Task 5).

---

### Task 1: Schedule and rosters

**Files:**
- Modify: `fhdb/endpoints.py` (add `teams()` and `roster(tricode)`), `fhdb/fetch.py`, `fhdb/cli.py` (cmd_fetch caches the schedule for every season, and rosters when the season is current), `fhdb/build.py` (writes `schedule` and `rosters`)
- Create: `fhdb/schedule.py`, `tests/test_schedule.py`

**Interfaces:**
- Produces:
  - **`schedule.parse_schedule(season_games_json: dict, season: int) -> list[dict]`**
    - Columns: `game_id, season, game_type, date, home_id, away_id, final`, from `id, gameType, gameDate, homeTeamId, visitingTeamId, gameStateId == 7`.
    - Types 2 and 3 only.
  - **`schedule.parse_roster(roster_json: dict, team_id: int) -> list[dict]`**
    - Columns: `player_id, team_id, position` (C/L/R/D/G, from each player's `positionCode` across `forwards`, `defensemen` and `goalies`).
  - **`fetch.fetch_schedule(season: int, root: Path, fetched_at: str) -> list[GameRef]`**
    - Fetches `endpoints.season_games(season)` once.
    - Caches it at `f"{season}/schedule"` with `cache.write_version`.
    - Returns refs exactly as `list_season_games` does. `cmd_fetch` uses it instead of `list_season_games`.
  - **`fetch.fetch_rosters(root: Path, fetched_at: str) -> None`**
    - Fetches `teams()` and keeps teams that appear in the current season's cached schedule.
    - For each, caches `f"rosters/{team_id}"`.
  - **Build writes:**
    - `schedule`: every cached season's latest schedule
    - `rosters`: latest version per team, with an `as_of` column (the fetched_at of that version)
    - Both are replaced each build.

- [ ] **Step 1: Write the failing tests** with inline JSON:

```python
def test_parse_schedule_keeps_future_games():
    rows = parse_schedule({"data": [
        {"id": 2026021344, "gameType": 2, "gameDate": "2027-04-10", "homeTeamId": 54, "visitingTeamId": 26, "gameStateId": 1},
        {"id": 2026010001, "gameType": 1, "gameDate": "2026-09-20", "homeTeamId": 1, "visitingTeamId": 2, "gameStateId": 7}]}, 20262027)
    assert rows == [{"game_id": 2026021344, "season": 20262027, "game_type": 2, "date": date(2027, 4, 10),
                     "home_id": 54, "away_id": 26, "final": False}]

def test_parse_roster_all_positions():
    rows = parse_roster({"forwards": [{"id": 1, "positionCode": "C"}], "defensemen": [{"id": 2, "positionCode": "D"}],
                         "goalies": [{"id": 3, "positionCode": "G"}]}, 10)
    assert {(r["player_id"], r["position"]) for r in rows} == {(1, "C"), (2, "D"), (3, "G")} and {r["team_id"] for r in rows} == {10}
```

- [ ] **Step 2: Run them; they should fail.** Run `.venv/Scripts/python -m pytest tests/test_schedule.py -q`. Expected: ImportError.
- [ ] **Step 3: Implement** the parsers, the endpoints, the two fetch functions, the `cmd_fetch` wiring and the build tables.
- [ ] **Step 4: Run the whole suite; it should pass.** Run `.venv/Scripts/python -m pytest -q`.
- [ ] **Step 5: Commit.** `git commit -m "feat: cache schedule and current rosters; schedule and rosters tables"`

### Task 2: Scoring and overrides config

**Files:**
- Create: `fhdb/proj_config.py`, `scoring.example.toml`, `overrides.example.toml`, `tests/test_proj_config.py`
- Modify: `.gitignore` (add `scoring.toml` and `overrides.toml`; these are the user's own copies)

**Interfaces:**
- Produces:
  - **`ConfigError(Exception)`**
  - **`SKATER_CATS`** and **`GOALIE_CATS`**: tuples in the Global Constraints order.
  - **`Scoring`** (frozen dataclass): `skater: dict[str, float]`, `goalie: dict[str, float]`, `end_date: date | None`, `digest: str` (sha1[:8] of the normalized weights).
  - **`load_scoring(path: Path) -> Scoring`**
    - Missing categories count as 0.
    - Unknown keys raise `ConfigError("unknown skater categories: [...]; valid: [...]")`.
    - `end_date` is optional (ISO date).
  - **`Override`** (frozen dataclass): `player_id: int`, `out_until: date | None`, `pp_share: float | None`, `exclude: bool`.
  - **`load_overrides(path: Path | None, players: pd.DataFrame) -> list[Override]`**
    - `players` has `player_id`, `first_name`, `last_name`.
    - Each entry has `id` or `name`.
    - Name matching is case-insensitive on "first last". No match, or more than one, raises `ConfigError` listing the candidates.
    - An unknown `id` raises `ConfigError`.
    - A missing file returns `[]`.
- `scoring.example.toml` is the spec's example. `overrides.example.toml` is the spec's example with fake ids, commented out.

- [ ] **Step 1: Write the failing tests.**

```python
def test_scoring_defaults_and_unknown_key(tmp_path):
    f = tmp_path / "s.toml"
    f.write_text('end_date = "2027-03-30"\n[skater]\nG = 3\nA = 2\n[goalie]\nW = 4\n')
    s = load_scoring(f)
    assert s.skater["G"] == 3 and s.skater["HIT"] == 0 and s.end_date == date(2027, 3, 30)
    f.write_text("[skater]\nGOALZ = 1\n")
    with pytest.raises(ConfigError, match="unknown skater categories"):
        load_scoring(f)

def test_override_name_matching(tmp_path):
    players = pd.DataFrame({"player_id": [1, 2, 3], "first_name": ["Sebastian", "Sebastian", "Connor"],
                            "last_name": ["Aho", "Aho", "McDavid"]})
    f = tmp_path / "o.toml"
    f.write_text('[[player]]\nname = "connor mcdavid"\nout_until = "2026-12-01"\n')
    assert load_overrides(f, players) == [Override(3, date(2026, 12, 1), None, False)]
    f.write_text('[[player]]\nname = "Sebastian Aho"\nexclude = true\n')
    with pytest.raises(ConfigError, match="ambiguous"):
        load_overrides(f, players)
    f.write_text('[[player]]\nid = 99\nexclude = true\n')
    with pytest.raises(ConfigError, match="unknown player id"):
        load_overrides(f, players)
```

- [ ] **Step 2: Run them; they should fail.** Run `.venv/Scripts/python -m pytest tests/test_proj_config.py -q`. **Step 3:** implement. **Step 4:** run them; they should pass (2 passed). **Step 5:** commit with `git commit -m "feat: scoring and overrides config"`.

### Task 3: Talent posteriors

**Files:**
- Create: `fhdb/proj_inputs.py` (talent part), `tests/proj_synth.py`, `tests/test_proj_talent.py`

**Interfaces:**
- Consumes: the study panels (`fhdb.study_data`), the constants tables, `study_age.age_on`, and `study_prospects.nhle_peak`.
- Produces:
  - **`Constants`** (dataclass): `rel, pers, age, prospect_model, equiv, rink, pp_moves, goalie_findings` (DataFrames).
    - `constants_from_db(con) -> Constants`
    - `constants_from_fit(panels, players, careers, seasons) -> Constants` (for the backtest; calls `study.analyse` restricted to `seasons`)
  - **`posterior(N, D, m0, v0, npu) -> tuple[np.ndarray, np.ndarray]`**: mean and variance (Global Constraints formula), vectorized.
  - **`SKATER_RATES`**: `{"ev_points": ("ev_points", "toi_ev_min"), "ppp": ("ppp", "toi_pp_min"), "shp": ("shp", "toi_sh_min"), "sog": ("sog", "toi_min"), "hits", "blocks", "pim", "fow", "fol", "takeaways", "giveaways"}`
    - Each entry maps a stat to its (num, den) panel columns.
    - `fol` has no step 3 constants: fit it here with `study_reliability.reliability` on the same panel. Same for `goal_share` (num goals, den points, kind prop).
  - **`skater_talent(panel, players, careers, constants, as_of: date, season: int) -> pd.DataFrame`**
    - One row per skater who played this season before `as_of`, or appears in `rosters`.
    - Columns:
      - `player_id`, `position_group`, `age`
      - `{rate}_mean` and `{rate}_var` for every SKATER_RATES key and `goal_share`
      - `note` (`;`-joined: `"no NHL history"`, `"shp position mean"`, `"breakout +x%"`)
    - Only panel rows with `date < as_of` are used: the current season is the data, earlier seasons are the prior.
    - **goal_share prior mean:**
      - `(shrunk ixg/60 + pooled shooter_skill gax per shot × shrunk sog/60) / shrunk points/60`, clipped to [0.1, 0.9]
      - uses the `shooter_skill` table (pooled window) when present, else gax 0
      - prior variance = the goal_share σ² from its own reliability fit
    - **No NHL history:** if the player has an NHLe peak (`nhle_peak` over careers), scale every scoring-rate prior mean by `nhle_peak / position mean points_pg`, clipped to [0.3, 1.5]. Otherwise use the position mean with v₀ = σ².
  - `tests/proj_synth.py` provides `make_world(seed=0)`. It returns `(panels, players, careers, constants, schedule, rosters)` for a 4-team synthetic league:
    - 2 completed seasons plus the current season (20 games played, 40 remaining)
    - built on `tests.study_synth.make_everything` and `study.analyse`

- [ ] **Step 1: Write the failing tests.**

```python
def test_posterior_matches_shrink():
    m, v = posterior(np.array([10.0]), np.array([500.0]), np.array([0.02]), np.array([1e-4]), np.array([0.02]))
    k = 0.02 / 1e-4
    assert m[0] == pytest.approx((10 + k * 0.02) / (500 + k)) and v[0] == pytest.approx(0.02 / (500 + k))

def test_more_games_narrow_talent():
    w = make_world()
    early = skater_talent(*_args(w, games=5)).set_index("player_id")
    late = skater_talent(*_args(w, games=20)).set_index("player_id")
    assert (late.sog_var < early.sog_var).mean() > 0.95

def test_unknown_callup_gets_position_prior():
    w = make_world()
    t = skater_talent(*_args(w, extra_roster_player=999999)).set_index("player_id")
    assert "no NHL history" in t.loc[999999, "note"] and np.isfinite(t.loc[999999, "ev_points_mean"])
```

  `_args(w, games=20, extra_roster_player=None)` builds the call with `as_of` = the date after the given number of current-season games.

- [ ] **Step 2: Run them; they should fail.** Run `.venv/Scripts/python -m pytest tests/test_proj_talent.py -q`. **Step 3:** implement. **Step 4:** run them; they should pass (3 passed). **Step 5:** commit with `git commit -m "feat: projection talent posteriors"`.

### Task 4: Role, availability, team and goalie inputs

**Files:**
- Modify: `fhdb/proj_inputs.py`
- Create: `tests/test_proj_context.py`

**Interfaces:**
- Produces:
  - **`skater_role(panel, constants, as_of, season) -> pd.DataFrame`**
    - Per skater: `player_id, team_id` (team of his latest game before as_of, else roster), `toi_ev_pg, toi_pp_pg, toi_sh_pg` (shrunk role posterior means), `team_pp_min_pg`.
    - Also returns module-level `PP_MOVE` = `(p_move, deltas: np.ndarray)`:
      - p_move = movers at cut 20 ÷ eligible skater-seasons at cut 20 (from the panel)
      - deltas = `rest_share − first_share` from `pp_share_moves` at cut 20
  - **`availability(panel, schedule, as_of, season) -> tuple[pd.DataFrame, np.ndarray]`**
    - Per skater/goalie: `player_id, p_spell`.
      - A spell starts on a team game the player missed after having played, before as_of, over the current and up to 3 prior seasons.
      - p_spell = (spells + 82·m_pos) / (available games + 82), where m_pos is the position mean.
    - Also returns the league array of spell lengths (consecutive team games missed).
  - **`team_context(tpanel, constants, as_of, season) -> pd.DataFrame`**
    - Per team: `team_id`, then shrunk `gf_pg, xgf60, xga60, sa60`, `env_var` (= max(0, (var(gf) − mean(gf)) / mean(gf)²) over all team-games), `xgf_factor` (= xgf60 / league mean) and `xga_factor`.
  - **`env_ratio(panel, teams) -> pd.Series`**: per player, current team's `xgf_factor` ÷ the minute-weighted `xgf_factor` of the teams his prior-season minutes came from. 1.0 if no history.
  - **`goalie_inputs(gpanel, rosters, constants, as_of, season) -> pd.DataFrame`**
    - Per goalie: `player_id, team_id, start_share, sv_mean, sv_var`.
    - start_share = (starts this season + 10·prev_share) / (team games + 10), with prev_share 0.3 if none, normalized to sum to 1 per team.
    - sv is the posterior from the `sv_pct` constants.
    - Also a module-level `B2B_STARTER_FACTOR` = the league rate at which the top-share goalie starts the second game of a back-to-back, divided by his overall start rate.
  - **`REPLACEMENT_GOALIE`**: player_id −team_id, sv_mean = the league μ, start_share 1, `reported=False`. Used for a team with no goalie.

- [ ] **Step 1: Write the failing tests** (use `make_world`, mutating copies):

```python
def test_traded_player_projects_on_new_team():
    w = traded_world()   # make_world with player P moved from team 1 to team 2 for his last 5 current-season games
    role = skater_role(*_role_args(w)).set_index("player_id")
    assert role.loc[P, "team_id"] == 2
    ratio = env_ratio(w.panels["player"], team_context(*_team_args(w)))
    assert np.isfinite(ratio.loc[P])

def test_goalie_shares_sum_to_one_and_replacement():
    w = three_goalie_world()   # team 1 rosters three goalies; team 4 has none
    g = goalie_inputs(*_goalie_args(w))
    sums = g.groupby("team_id").start_share.sum()
    assert np.allclose(sums, 1.0) and (g[g.team_id == 4].player_id < 0).all()

def test_spells_are_clumpy():
    w = make_world()
    _, lengths = availability(*_avail_args(w))
    assert lengths.min() >= 1 and lengths.size > 0
```

- [ ] **Step 2: Run them; they should fail.** Run `.venv/Scripts/python -m pytest tests/test_proj_context.py -q`. **Step 3:** implement. **Step 4:** run them; they should pass (3 passed). **Step 5:** commit with `git commit -m "feat: projection role, availability, team and goalie inputs"`.

### Task 5: Simulation engine

**Files:**
- Create: `fhdb/proj_sim.py`, `tests/test_proj_sim.py`

**Interfaces:**
- Consumes: Tasks 3–4 outputs, the remaining schedule (`schedule` rows with `as_of ≤ date ≤ end_date` and `game_type = 2`), `rink_bias` (latest season per venue, factor_shrunk), overrides.
- Produces:
  - **`ProjectionInputs`** (dataclass): `skaters` (talent ⋈ role ⋈ availability ⋈ env_ratio), `goalies`, `teams`, `games` (remaining schedule), `rink`, `spell_lengths`, `pp_move`, `b2b_factor`, `overrides: list[Override]`, `var_multiplier: dict[str, float]` (default 1.0 for F, D and G).
  - **`build_inputs(con_or_panels, constants, as_of, season, end_date, overrides) -> ProjectionInputs`**
  - **`simulate(inp: ProjectionInputs, n_sims=2000, seed=0) -> dict[str, np.ndarray]`**
    - Keys are the categories plus `GP` and `GS` (goalie starts).
    - Skater arrays have shape (n_skaters, n_sims), in `inp.skaters` order; goalie arrays are (n_goalies, n_sims) for reported goalies.
- **Algorithm per skater**, with `rng = default_rng([seed, player_id])`:
  1. **Talent:** draw from Gamma or Beta with mean `_mean` and variance `_var × var_multiplier[pos]`.
  2. **Availability mask over his team's remaining games:**
     - per game, start a spell with p_spell, then mark the next `L ~ spell_lengths` games missed
     - `out_until` forces games before that date missed
     - `exclude` drops the player
  3. **PP change:** with probability p_move, pick a random game; from then on, `toi_pp_pg += delta × team_pp_min_pg` (≥ 0). An override `pp_share` sets `toi_pp_pg = pp_share × team_pp_min_pg` for all games.
  4. **Per-game multipliers:**
     - team environment: Gamma(mean 1, var env_var), drawn per (team-game, sim) and **shared by teammates**, so draws come from a team-level RNG `default_rng([seed, team_id])`
     - opponent factor: opponent `xga_factor` for points and SOG
     - rink factor: `rink.factor_shrunk` for hits, blocks, takeaways and giveaways at the venue (1.0 if missing)
  5. **Expected totals** per sim = Σ over available games of (rate × minutes × multipliers). EV and PP points also × env_ratio.
  6. **Draws:**
     - Poisson for EV/PP/SH points, SOG, HIT, BLK, PIM, FOW, FOL, TK and GV
     - goals by strength ~ Binomial(points by strength, goal_share talent)
     - PLUSMINUS = Poisson(xgf60 × team env × toi_ev / 60) − Poisson(xga60 × toi_ev / 60), using his team's rates
- **Per remaining team game:**
  - **Starter:** chosen by start_share, with the top goalie's probability × b2b_factor on the second night of a back-to-back (renormalized).
  - **Shots against** ~ Poisson(team sa60 × opponent `xgf_factor`).
  - **Saves** ~ Binomial(SA, sv talent of the starter for that sim); GA = SA − saves.
  - **Team goals** ~ Poisson(gf_pg × env × opponent `xga_factor`).
  - **Result:** W if goals > GA, L if <; on a tie, a coin flip gives W, or OTL to the starter.
  - **SO** if GA = 0.
  - **Replacement goalies** are simulated but not returned.

- [ ] **Step 1: Write the failing tests.**

```python
def test_expected_goals_match_rate_times_minutes():
    inp = fixed_inputs(n_games=40, toi=18.0, ev_points_rate=0.04, goal_share=0.4, talent_var=1e-12, env_var=0.0)
    out = simulate(inp, n_sims=4000)
    assert out["G"][0].mean() == pytest.approx(0.04 * 18 * 0.8 * 40 * 0.4, rel=0.05)   # toi_ev = 0.8 * toi

def test_more_talent_uncertainty_wider_range():
    narrow = simulate(fixed_inputs(talent_var=1e-12), 3000)["PTS"][0]
    wide = simulate(fixed_inputs(talent_var=4e-4), 3000)["PTS"][0]
    assert np.percentile(wide, 90) - np.percentile(wide, 10) > np.percentile(narrow, 90) - np.percentile(narrow, 10)

def test_same_seed_same_output_and_override_isolated():
    inp = fixed_inputs(n_players=3)
    a, b = simulate(inp, 500, seed=7), simulate(inp, 500, seed=7)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    c = simulate(replace(inp, overrides=[Override(inp.skaters.player_id[0], date(2099, 1, 1), None, False)]), 500, seed=7)
    assert c["GP"][0].max() == 0 and np.array_equal(a["G"][1], c["G"][1])

def test_out_until_zeroes_games():
    inp = fixed_inputs()
    c = simulate(replace(inp, overrides=[Override(inp.skaters.player_id[0], inp.games.date.max() + timedelta(days=1), None, False)]), 200)
    assert c["GP"][0].max() == 0

def test_goalie_wins_follow_team_strength():
    out = simulate(two_team_goalie_inputs(strong_gf=4.0, weak_gf=2.0), 2000)
    assert out["W"][0].mean() > out["W"][1].mean()
```

  `fixed_inputs(**kw)` and `two_team_goalie_inputs(**kw)` live in `tests/proj_synth.py` and build `ProjectionInputs` directly, with no database.

- [ ] **Step 2: Run them; they should fail.** Run `.venv/Scripts/python -m pytest tests/test_proj_sim.py -q`. **Step 3:** implement. **Step 4:** run them; they should pass (5 passed). **Step 5:** commit with `git commit -m "feat: Monte Carlo season simulation"`.

### Task 6: Scoring, percentiles, outputs, `fhdb project`

**Files:**
- Create: `fhdb/proj_output.py`, `fhdb/project.py`, `tests/test_proj_output.py`
- Modify: `fhdb/cli.py` (`project` subcommand: `--scoring` default `scoring.toml`, else `scoring.example.toml`; `--overrides` default `overrides.toml` if present; `--sims 2000`; `--seed 0`; `--as-of` default today; `--db`; `--rescore` to re-score the saved simulation arrays without simulating; exit 2 on `ConfigError`), `README.md`

**Interfaces:**
- Produces:
  - **`fantasy_points(sims: dict[str, np.ndarray], weights: dict[str, float], cats: tuple[str, ...]) -> np.ndarray`**: the Σ of weight × category over its own population.
  - **`summarize(inp, sims, scoring, to_date: pd.DataFrame) -> pd.DataFrame`**
    - The `projections` columns from the spec.
    - `exp_games` = mean GP (GS for goalies). `games_remaining` = his team's remaining games.
    - `fp_to_date` uses the same weights on season-to-date stats.
    - `full_p50` = fp_to_date + fp_p50.
    - `range` = fp_p90 − fp_p10.
  - **`to_date_stats(con, season, as_of) -> pd.DataFrame`**: category totals per player from `player_games` and `goalie_games` with `date < as_of`, regular season.
  - **`project.run(db_path, scoring_path, overrides_path, n_sims, seed, as_of, out_dir) -> pd.DataFrame`**
    - Writes the `projections` and `projection_runs` tables (run id, as_of, sims, seed, scoring digest, var_multiplier, elapsed seconds).
    - Writes `data/projections.csv` (all) and `data/projections.md` (top 300 skaters, top 60 goalies by fp_p50, with fp_p10, fp_p50, fp_p90, range, exp_games and note).
  - **Saved arrays:** `run` saves the simulation arrays and player order to `data/projection_sims.npz` (float32). `project.rescore(db_path, scoring_path, out_dir) -> pd.DataFrame` loads them and rewrites the outputs without simulating (spec success criterion 3).

- [ ] **Step 1: Write the failing tests.**

```python
def test_rescoring_changes_ranks_without_resimulating():
    sims = {"G": np.array([[10.0] * 5, [2.0] * 5]), "HIT": np.array([[0.0] * 5, [100.0] * 5])}
    goals_league = fantasy_points(sims, {"G": 3, "HIT": 0}, ("G", "HIT"))
    hits_league = fantasy_points(sims, {"G": 3, "HIT": 0.5}, ("G", "HIT"))
    assert goals_league[0].mean() > goals_league[1].mean() and hits_league[1].mean() > hits_league[0].mean()

def test_no_games_left():
    inp = fixed_inputs(n_games=0)
    df = summarize(inp, simulate(inp, 100), example_scoring(), to_date=fixed_to_date(inp))
    assert (df.exp_games == 0).all() and (df.full_p50 == df.fp_to_date).all()
```

- [ ] **Step 2: Run them; they should fail.** Run `.venv/Scripts/python -m pytest tests/test_proj_output.py -q`. **Step 3:** implement, plus the CLI and README rows. **Step 4:** run the whole suite; it should pass.
- [ ] **Step 5: Real run.**
  - Run: `.venv/Scripts/fhdb fetch --since-last && .venv/Scripts/fhdb build --season 20262027 && .venv/Scripts/fhdb project && head -40 data/projections.md`.
  - Expected:
    - it finishes in about 3 minutes or less (check `projection_runs.elapsed`)
    - the top skaters are recognizable stars
    - `range` is wider for young or low-sample players than for established veterans
  - Record the timing in the ledger.
- [ ] **Step 6: Commit.** `git commit -m "feat: fhdb project — scoring, percentiles, outputs"`

### Task 7: Backtest and variance calibration

**Files:**
- Create: `fhdb/proj_backtest.py`, `tests/test_proj_backtest.py`
- Modify: `fhdb/cli.py` (`project-backtest` subcommand: `--scoring`, `--sims` default 500, `--db`), `README.md`

**Interfaces:**
- Produces:
  - **`as_of_dates(games: pd.DataFrame, season: int) -> dict[int, date]`**: `{20: d20, 41: d41}`, the date on which the median team reached that many regular-season games.
  - **`truncate(panels, season, as_of) -> dict`**: panels with that season's rows on or after `as_of` removed, and later seasons removed.
  - **`backtest(db_path, scoring, n_sims, seasons=None) -> tuple[pd.DataFrame, pd.DataFrame]`** returns `(per_player, summary)`.
    - Seasons are completed seasons with a prior season in the database.
    - For each season S and cut: constants come from `constants_from_fit(..., seasons = completed − {S})`, the projection from `truncate`, and actual ROS fantasy points from that season's games on or after as_of.
    - `per_player`: season, cut, player_id, position_group, fp_p10, fp_p50, fp_p90, actual, base_pace, base_last.
    - `summary`: position group × cut, with `coverage_10_90`, `below_p10`, `above_p90`, `mae_model`, `mae_pace`, `mae_last`, `spearman_top` (top 300 skaters / 60 goalies by median).
  - **`fit_var_multiplier(per_player_by_mult: dict[float, pd.DataFrame]) -> dict[str, float]`**
    - Only if raw coverage misses 75–85%. Grid {1.0, 1.25, 1.5, 2.0, 3.0}.
    - Nested: for each held-out season, choose the multiplier on the other seasons and score the held-out one.
    - Returns the multiplier chosen on all seasons, plus the nested coverage for the report.
  - The chosen multipliers go in a `projection_calibration` table, which `fhdb project` reads.
  - Writes `data/projection-backtest.md` and the `projection_backtest` table.

- [ ] **Step 1: Write the failing tests.**

```python
def test_truncate_hides_the_future():
    w = make_world()
    t = truncate(w.panels, w.current_season, date(2026, 12, 1))
    for p in t.values():
        cur = p[p.season == w.current_season]
        assert cur.empty or (pd.to_datetime(cur.date) < pd.Timestamp("2026-12-01")).all()

def test_backtest_fits_constants_without_target_season(monkeypatch):
    seen = []
    real = proj_inputs.constants_from_fit
    monkeypatch.setattr(proj_inputs, "constants_from_fit", lambda p, pl, c, s: seen.append(s) or real(p, pl, c, s))
    per, summary = backtest_world(make_world(n_completed=3), n_sims=50)   # wrapper over backtest() for synthetic panels
    assert seen and all(t not in s for t, s in zip(per.season.unique(), seen))
    assert {"coverage_10_90", "mae_model", "mae_pace"} <= set(summary.columns)
```

  `backtest()` takes panels through an internal `_backtest(panels, players, careers, schedule, rosters, scoring, n_sims, seasons)`, so `backtest_world` can call it.

- [ ] **Step 2: Run them; they should fail.** Run `.venv/Scripts/python -m pytest tests/test_proj_backtest.py -q`. **Step 3:** implement. **Step 4:** run the whole suite; it should pass.
- [ ] **Step 5: Real backtest.**
  - Run: `.venv/Scripts/fhdb project-backtest && head -40 data/projection-backtest.md`.
  - Expected: a summary table. Record coverage and MAE against the baselines in `docs/api-notes.md` under "Projections backtest".
  - If coverage misses, the multiplier is fitted and recorded. Re-run `fhdb project` to apply it.
- [ ] **Step 6: Commit.** `git commit -m "feat: projection backtest and variance calibration"`
