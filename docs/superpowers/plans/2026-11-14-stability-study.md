# Stability Study Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure, for every fantasy-relevant stat, how reliable it is (stabilization constant K), how it persists year to year (ρ), how it ages, how prospects break out, and how rinks bias scorer stats. Validate all of it on rest-of-season prediction, and write tables plus `data/study-report.md`.

**Architecture:**
- **Data:** `fhdb/careers` parsing (in `players.py`) adds a `career_seasons` table at build time. `fhdb/study_data.py` assembles three game-level panels (player, goalie, team) and the stat registry.
- **One generic estimator.** `study_reliability.reliability(rows, num, den)` uses game-level empirical noise, so overdispersion is automatic, and produces K for every stat kind.
- **Analysis modules:** rink bias, age curves, validation, prospects and goalies each consume the panels, the registry and the reliability results.
- **Orchestration:** `fhdb/study.py` runs everything, writes tables and the report, and backs the `fhdb study` command.

**Tech Stack:** Python 3.14, DuckDB, pandas, numpy, scipy (no new dependencies), pytest.

**Spec:** `docs/superpowers/specs/2026-11-14-stability-study-design.md`

## Global Constraints

- **Data:** regular season only (`game_type = 2`). Seasons fitted = completed seasons (`fhdb.xg_model.completed_seasons`). No new downloads; study modules must not import `fhdb.http`.
- **Minimum samples:**
  - skater-season: ≥ 10 GP
  - goalie-season: ≥ 5 starts
  - a **start** is the goalie with the most TOI for his team in a game
- **Cuts:**
  - skaters: c ∈ {10, 20, 30, 41, 60} games, eligible if GP ≥ c + 20
  - goalies: c ∈ {5, 10, 20, 30} starts, eligible if starts ≥ c + 10
  - validation is leave-one-season-out: constants are fitted without the target season
- **Rink-adjusted stats:** hits, blocks, takeaways and giveaways are divided by the venue's shrunk rink factor *before* reliability, persistence, age curves and validation.
- **K disagreement flag:** set when `max(K_mom, K_split) / min(K_mom, K_split) > 2`.
- **Age** is measured on 1 February of the season's second calendar year, from `players.birth_date`.
- **Age-curve survivor correction:**
  - A dropout after age a has a qualifying season s, no qualifying season later in the data, and s is not the last completed season.
  - Its imputed next value is `min(value_a + uncorrected_delta(a), replacement)`.
  - Replacement is the 10th percentile of regressed values at the same position and age band. Age bands: ≤ 23, 24–27, 28–31, 32+.
  - The correction applies only to `AGE_CORRECTED` stats; it is not run iteratively.
- **NHLe:**
  - A transition is ≥ 20 GP in league L in season s, then ≥ 20 NHL GP in s + 1, at age ≤ 25.
  - factor = (Σ NHL pts / Σ NHL GP) / (Σ L pts / Σ L GP), computed per F and D.
  - The main cohort is NHL seasons ≥ 20102011.
  - Leagues with < 30 transitions are chained through the intermediate league M with the most L→M transitions, provided M has a direct factor.
  - Bootstrap ≥ 500 resamples, by player.
- **Breakout:**
  - Covers skaters aged ≤ 24.
  - Outcome: change in regressed points per game, minus the age-curve delta. Secondary outcome: points/60.
  - Tiers: draft band × NHLe-peak tercile.
    - Draft bands: 1–10, 11–32, 33–96, 97+ or undrafted.
    - A cell needs n ≥ 30. If any tercile in a (band, age) cell is short, that cell collapses to `all`.
- **`fhdb study` refuses with a one-line error** (exit 2) if there are fewer than 5 completed seasons, or if `xg_shots` lacks any completed season.
- **Tests:** only for important flows (user preference). The plan names them all; add no others.

## Review Focus

1. **Players traded mid-season:**
   - One player-season can carry two `team_id`s.
   - Panels must keep per-game team context (PP share uses that game's team PP minutes).
   - Reliability groups by (player, season), not by team.
   - Covered by `test_traded_player_is_one_group` (Task 3).
2. **Zero-exposure games or seasons** (0 PP minutes, 0 SOG, 0 on-ice goals):
   - Must not divide by zero or produce inf/NaN Ks.
   - Groups with total den = 0 are dropped from that stat.
   - Covered by `test_zero_exposure_groups_dropped` (Task 4).
3. **Short seasons** (2012-13 at 48 games; 2019-20 and 2020-21):
   - Cells that can't meet the cut + remaining thresholds are skipped and listed, not crashed on or silently averaged.
   - Covered by `test_short_season_cells_listed` (Task 6).
4. **Players with no birth date or no draft data:**
   - No birth date: excluded from age and breakout analysis.
   - No draft data: treated as undrafted.
   - Neither case crashes.
   - Covered by `test_missing_birth_date_and_undrafted` (Task 5).
5. **Leagues with no path to the NHL** (no direct factor and no chain):
   - Reported as NaN with `via = 'none'`.
   - Their players get no NHLe peak, and so fall into the lowest tercile rather than crashing the tiering.
   - Covered by `test_unreachable_league_has_no_factor` (Task 7).

---

### Task 1: `career_seasons` from cached player pages

**Files:**
- Modify: `fhdb/players.py` (add `career_rows`), `fhdb/build.py` (`load_players` also collects careers; `build` writes `career_seasons`)
- Create: `tests/test_careers.py`

**Interfaces:**
- Produces:
  - `players.career_rows(landing: dict) -> list[dict]`
    - one row per `seasonTotals` entry with `gameTypeId == 2`, for **all leagues including NHL**
    - columns: `player_id, season, league, team, gp, goals, assists, points, gaa, sv_pct`
    - goalie fields are None for skaters; missing values are None
  - DuckDB table `career_seasons`, replaced on every `fhdb build`, with the same columns.

- [ ] **Step 1: Write the failing test** (`tests/test_careers.py`), using an inline landing dict with:
  - an OHL row
  - an NHL row
  - a playoff row (`gameTypeId` 3)
  - a WJC row with `points` missing

```python
def test_career_rows_all_leagues_regular_season_only():
    rows = career_rows(LANDING)
    assert {r["league"] for r in rows} == {"OHL", "NHL", "WJC-A"}
    ohl = next(r for r in rows if r["league"] == "OHL")
    assert (ohl["season"], ohl["gp"], ohl["goals"], ohl["assists"], ohl["points"], ohl["team"]) == (20152016, 60, 30, 40, 70, "London")
    assert next(r for r in rows if r["league"] == "WJC-A")["points"] is None
```

- [ ] **Step 2: Run it; it should fail.** Run: `.venv/Scripts/python -m pytest tests/test_careers.py -q`. Expected: ImportError.
- [ ] **Step 3: Implement `career_rows`, and wire it into `load_players` and `build`.** In `build`, write the table with the same replace pattern as `official_totals`.
- [ ] **Step 4: Run the whole suite; it should pass.** Run: `.venv/Scripts/python -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit.** Run `git add fhdb/players.py fhdb/build.py tests/test_careers.py`, then `git commit -m "feat: career_seasons table from cached player pages"`.

### Task 2: Panels and stat registry

**Files:**
- Create: `fhdb/study_data.py`, `tests/study_helpers.py`, `tests/test_study_data.py`

**Interfaces:**
- Consumes: the tables `player_games, goalie_games, games, events, event_on_ice, shots, xg_shots, players`.
- Produces:

  - **`Stat`** (frozen dataclass): `name: str, kind: str, num: str, den: str, level: str, positions: tuple[str, ...], unit: str`
    - `kind` ∈ {`rate`, `prop`, `role`, `diff`}. `diff` gets K_split only.
    - `level` ∈ {`player`, `goalie`, `team`}.
    - `unit` is a label for the report: `minutes`, `shots`, `games`, `starts`, `faceoffs`, `on-ice goals`, `team PP minutes`.

  - **`STATS: tuple[Stat, ...]`**, exactly as below (num/den are panel columns; `games` is a column of 1s).

    **Player rates** (positions F, D unless noted):

    | stat | num / den |
    |---|---|
    | goals | goals / toi_min |
    | assists | assists / toi_min |
    | a1 | a1 / toi_min |
    | a2 | a2 / toi_min |
    | points | points / toi_min |
    | primary_points | primary_points / toi_min |
    | ev_points | ev_points / toi_ev_min |
    | ppp | ppp / toi_pp_min |
    | shp | shp / toi_sh_min |
    | sog | sog / toi_min |
    | ixg | ixg / toi_min |
    | hits | hits / toi_min |
    | blocks | blocks / toi_min |
    | pim | pim / toi_min |
    | takeaways | takeaways / toi_min |
    | giveaways | giveaways / toi_min |
    | fow | fow / toi_min (F only) |

    **Player proportions:**

    | stat | num / den |
    |---|---|
    | sh_pct | goals / sog |
    | fo_pct | fow / fo (F only) |
    | ipp | points / onice_gf |
    | onice_sh_pct | onice_gf / onice_sf |
    | pp_share | toi_pp_min / team_pp_min |

    **Player role** (per game): `toi_pg`, `toi_ev_pg`, `toi_pp_pg`, `toi_sh_pg` (num = matching `*_min`, den = games), and `points_pg` (points / games).

    **Player diff:** `plus_minus` (plus_minus / games) and `finishing` (goals_minus_ixg / sog).

    **Goalie** (position G; rows are starts only, except `ga60`):

    | stat | kind | num / den |
    |---|---|---|
    | sv_pct | prop | saves / shots_against |
    | sv_pct_5v5 | prop | saves_5v5 / sa_5v5 |
    | gsax_per_shot | diff | gsax / unblocked_against |
    | wins_ps | role | win / games |
    | shutouts_ps | role | shutout / games |
    | saves_ps | role | saves / games |
    | ga60 | rate | ga / toi_min |

    **Team** (position `team`):

    | stat | kind | num / den |
    |---|---|---|
    | xgf60 | rate | xgf_ev / ev_min |
    | xga60 | rate | xga_ev / ev_min |
    | pp_min_pg | role | pp_min / games |
    | gf_pg | role | gf / games |
    | ga_pg | role | ga / games |
    | sa60 | rate | sa / toi_min |

  - **`RINK_STATS = ("hits", "blocks", "takeaways", "giveaways")`**
  - **`AGE_STATS`** = goals, primary_points, sog, ixg, sh_pct, hits, blocks, toi_pg, pp_share, points_pg, points, sv_pct, gsax_per_shot
  - **`AGE_CORRECTED`** = AGE_STATS minus {hits, blocks}

  - **`player_game_panel(con) -> pd.DataFrame`**
    - One row per regular-season skater game.
    - Columns:
      - identity: `game_id, season, date, player_id, team_id, opp_id, venue_id` (= games.home_id), `position_group` ('F' for C/L/R, 'D')
      - ice time: `toi_min, toi_ev_min, toi_pp_min, toi_sh_min`
      - production: `goals, a1, a2, assists, points, primary_points, ev_points, ppp, shp, sog, ixg, goals_minus_ixg`
      - physical and discipline: `hits, blocks, pim, takeaways, giveaways, fow, fol, fo, plus_minus`
      - on-ice and team: `onice_gf, onice_sf, team_pp_min, games` (= 1)
    - Derivations:
      - `ixg` = Σ `xg_shots.xg_flurry` for the shooter in that game
      - `takeaways` and `giveaways` count `events` by `player1`-role id; check the column names in `fhdb/events.py`
      - `onice_gf` and `onice_sf` = the player's team's goals, and goals + SOG, while he is on ice (via `event_on_ice`)
      - `team_pp_min` = Σ team skaters' `toi_pp` / 5 / 60 (`# ponytail: 5 skaters on a PP; 4v3 slightly undercounts`)
    - Rows from games with `shifts_missing` keep `toi_*` split columns as NaN.

  - **`goalie_game_panel(con) -> pd.DataFrame`**
    - One row per goalie appearance with TOI > 0.
    - Columns: `game_id, season, date, player_id, team_id, venue_id, started, toi_min, shots_against, saves, ga, saves_5v5, sa_5v5, xga, unblocked_against, gsax` (= xga − ga), `win, shutout, games`
    - `xga` = Σ `xg_shots.xg_cal` over unblocked, non-empty-net shots faced.

  - **`team_game_panel(con) -> pd.DataFrame`**
    - One row per team-game.
    - Columns: `game_id, season, team_id, opp_id, venue_id, ev_min, xgf_ev, xga_ev, pp_min, gf, ga, sa, toi_min` (= 60 + OT minutes), `games`
    - `ev_min` = Σ team skaters' `toi_ev` / 5 / 60.
    - `xgf_ev` and `xga_ev` = Σ `xg_cal` at strength '5v5', '4v4' or '3v3'. Ruling: EV, not pure 5v5, because a 5v5-only denominator isn't stored.

- [ ] **Step 1: Write the failing tests.** `tests/study_helpers.py` provides `fixture_db(tmp_path, game_ids) -> Path`:
  - writes fixture files into a raw layout with `fhdb.cache.write_version(root, f"{season}/{gid}/{kind}", data, "20260101T000000")`, where season comes from the game id
  - runs `fhdb.build.build(root, db)` (creating `root/players` empty if build needs it)
  - adds `CREATE TABLE xg_shots AS SELECT game_id, event_id, season, 0.1 AS xg, 0.1 AS xg_cal, 0.1 AS xg_flurry FROM shots WHERE type <> 'blocked-shot'`

```python
def test_panels_from_real_game(tmp_path):
    con = duckdb.connect(str(fixture_db(tmp_path, [2023020007])), read_only=True)
    p = player_game_panel(con)
    pg = con.execute("SELECT count(*), sum(goals), sum(sog) FROM player_games").fetchone()
    assert (len(p), p.goals.sum(), p.sog.sum()) == pg
    assert (p.points == p.goals + p.a1 + p.a2).all()
    scorers = p[p.goals > 0]
    assert (scorers.onice_gf >= scorers.goals).all()
    assert (p.team_pp_min > 0).any() and (p.toi_pp_min <= p.team_pp_min * 5 + 1e-9).all()
    g = goalie_game_panel(con)
    assert g.groupby("team_id").started.sum().tolist() == [1, 1]
    assert len(team_game_panel(con)) == 2
```

- [ ] **Step 2: Run them; they should fail.** Run: `.venv/Scripts/python -m pytest tests/test_study_data.py -q`. Expected: ImportError.
- [ ] **Step 3: Implement the registry and the three panel functions.** Use SQL in DuckDB where possible.
- [ ] **Step 4: Run them; they should pass.** Run: `.venv/Scripts/python -m pytest tests/test_study_data.py -q`. Expected: 1 passed.
- [ ] **Step 5: Commit.** Run `git add fhdb/study_data.py tests/study_helpers.py tests/test_study_data.py`, then `git commit -m "feat: study panels and stat registry"`.

### Task 3: Reliability and persistence

**Files:**
- Create: `fhdb/study_reliability.py`, `tests/study_synth.py`, `tests/test_study_reliability.py`

**Interfaces:**
- Consumes: the panels and `STATS`.
- Produces:

  - **`reliability(rows: pd.DataFrame, num: str, den: str, group=("player_id", "season"), kind="rate") -> dict`**, returning keys `mean, talent_sd, K_mom, K_split, overdispersion, n`. Algorithm:
    - Per group: N = Σnum, D = Σden, r = N/D, and the game-level cluster noise variance `v = Σ(num_g − r·den_g)² / D² · n_g/(n_g − 1)`.
    - Drop groups with D = 0 or n_g < 2.
    - μ = ΣN/ΣD.
    - between = D-weighted variance of r around μ.
    - σ² = max(between − D-weighted mean of v, 1e-12).
    - noise per unit = D-weighted mean of v·D.
    - `K_mom = noise_per_unit / σ²`. It is NaN for kind `diff`.
    - `overdispersion = noise_per_unit / μ` for rates, `/ (μ(1 − μ))` for proportions, NaN otherwise.
    - Split-half:
      - odd and even games by date within each group
      - Pearson r across groups where both halves have D > 0
      - Spearman–Brown: r_full = 2r / (1 + r)
      - `K_split = median(D) · (1 − r_full) / r_full`, or NaN if r_full ≤ 0
  - **`shrink(N, D, mu, K) -> float array`**: returns `(N + K·mu) / (D + K)`.
  - **`persistence(rows, num, den, K) -> dict`**, returning `rho, rho_raw, n_pairs`:
    - Take rates of groups in consecutive seasons for the same player.
    - rho_raw = Pearson r.
    - Each season's reliability = mean of D / (D + K).
    - `rho = rho_raw / sqrt(rel_1 · rel_2)`.
  - **`run_reliability(panels: dict[str, pd.DataFrame], seasons: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]`**
    - Returns `(stat_reliability, stat_persistence)`, one row per stat × position.
    - Goalie stats use started rows only, except `ga60`.
    - Skater groups need ≥ 10 GP; goalie groups need ≥ 5 starts.
    - `K = K_mom` if finite, else `K_split`.
    - `flag` is `"K disagree"` when the ratio exceeds 2, `"split only"` for `diff`, else `""`.

- `tests/study_synth.py`:
  - `make_rate_panel(n_players=400, seasons=(20212022, 20222023), games=82, mean=0.02, talent_sd=0.008, dispersion=1.0, rho=0.8, seed=0) -> pd.DataFrame`
  - Columns: `player_id, season, game_id, date, num, den` (den ≈ 15 minutes).
  - Gamma talent per player, correlated across seasons at `rho` on the latent scale.
  - Events are Poisson when `dispersion == 1`, else negative binomial with variance = dispersion × mean.

- [ ] **Step 1: Write the failing tests.**

```python
def test_k_recovered_poisson():
    p = make_rate_panel()
    r = reliability(p[p.season == 20212022], "num", "den")
    true_k = 0.02 / 0.008 ** 2
    assert abs(r["K_mom"] / true_k - 1) < 0.25 and abs(r["K_split"] / true_k - 1) < 0.35
    assert 0.85 < r["overdispersion"] < 1.15

def test_overdispersion_not_mistaken_for_talent():
    p = make_rate_panel(dispersion=2.0)
    r = reliability(p[p.season == 20212022], "num", "den")
    true_k = 2.0 * 0.02 / 0.008 ** 2
    assert r["overdispersion"] > 1.6 and abs(r["K_mom"] / true_k - 1) < 0.30

def test_persistence_recovers_rho():
    p = make_rate_panel(rho=0.8)
    K = reliability(p, "num", "den")["K_mom"]
    assert abs(persistence(p, "num", "den", K)["rho"] - 0.8) < 0.12

def test_traded_player_is_one_group():
    p = make_rate_panel(n_players=50).assign(team_id=10)
    p.loc[(p.player_id == 0) & (p.game_id % 2 == 0), "team_id"] = 20   # player 0 traded back and forth
    assert reliability(p, "num", "den")["n"] == reliability(p.drop(columns="team_id"), "num", "den")["n"] == 100

def test_zero_exposure_groups_dropped():
    p = make_rate_panel(n_players=50)
    p.loc[p.player_id == 0, "den"] = 0
    r = reliability(p, "num", "den")
    assert np.isfinite([r["K_mom"], r["K_split"], r["mean"]]).all() and r["n"] == 99   # 50 players x 2 seasons - 1
```

- [ ] **Step 2: Run them; they should fail.** Run: `.venv/Scripts/python -m pytest tests/test_study_reliability.py -q`. Expected: ImportError.
- [ ] **Step 3: Implement the four functions above.**
- [ ] **Step 4: Run them; they should pass.** Expected: 5 passed.
- [ ] **Step 5: Commit.** `git commit -m "feat: generic reliability (K) and persistence estimators"`

### Task 4: Rink scorer bias

**Files:**
- Create: `fhdb/study_rink.py`, `tests/test_study_rink.py`

**Interfaces:**
- Consumes: `player_game_panel`, `reliability`, `shrink`.
- Produces:
  - **`rink_factors(panel) -> pd.DataFrame`**, with columns `venue_id, season, stat, factor, factor_shrunk, n_games, rho`. For each RINK_STATS stat:
    - Build team-game sums: events and toi_min per (game, team).
    - For a game at venue A: observed = both teams' events there. Expected = Σ over both teams of (that team's events per minute in that season's games **not** at A) × its minutes in this game.
    - factor = Σobserved / Σexpected per (venue, season).
    - `factor_shrunk = shrink(Σobs, Σexp, 1.0, K)`, where K = `reliability` over venue-season groups with num = observed and den = expected per game.
    - `rho` = Pearson correlation of a venue's factor across consecutive seasons (same value on every row of that stat).
  - **`rink_adjust(panel, factors) -> pd.DataFrame`**: a new panel with each RINK_STATS column divided by `factor_shrunk` for that row's (venue, season).

- [ ] **Step 1: Write the failing test.** Use synthetic team-games: 8 teams, 1 season, each team hosting 20 games. Hits are Poisson(0.5/min × 60), and venue 1 records them ×1.5.

```python
def test_inflated_rink_recovered_and_adjusted():
    panel = _synthetic_hits()
    f = rink_factors(panel)
    hits = f[f.stat == "hits"].set_index("venue_id")
    assert 1.35 < hits.loc[1, "factor"] < 1.65 and hits.drop(1).factor.between(0.85, 1.15).all()
    adj = rink_adjust(panel, f)
    at1 = adj.venue_id == 1
    assert abs(adj.loc[at1, "hits"].sum() / panel.loc[at1, "hits"].sum() - 1 / hits.loc[1, "factor_shrunk"]) < 1e-9
```

- [ ] **Step 2: Run it; it should fail.** Run `.venv/Scripts/python -m pytest tests/test_study_rink.py -q`. **Step 3:** implement. **Step 4:** run it; it should pass (1 passed). **Step 5:** commit with `git commit -m "feat: rink scorer bias factors"`.

### Task 5: Age curves

**Files:**
- Create: `fhdb/study_age.py`, `tests/test_study_age.py`

**Interfaces:**
- Consumes: the panels (rink-adjusted), `players` (player_id, birth_date, position), `stat_reliability`, `shrink`.
- Produces:
  - **`age_on(season: int, birth_date) -> float`**: age on 1 Feb of `season % 10000`; NaN if no birth date.
  - **`season_values(panel, stat: Stat, rel_row) -> pd.DataFrame`**: one row per qualifying (player, season), with `player_id, season, position_group, N, D, value` (shrunk with K and μ), `age`.
  - **`age_curves(panels, players, rel: pd.DataFrame, stats=AGE_STATS) -> pd.DataFrame`**, with columns `stat, position, age, delta, delta_uncorrected, n`. Method:
    - Pair consecutive seasons and weight each pair by the harmonic mean of D.
    - Apply the dropout imputation from Global Constraints for `AGE_CORRECTED` stats, with weight `D_a / 2`.
    - Integer-age bins with n ≥ 20.
    - `delta` and `delta_uncorrected` are a weighted quadratic fit in age, evaluated at each bin.
    - Rows for bins with n < 20 are omitted.

- [ ] **Step 1: Write the failing tests.** The synthetic population is born 1985–2000 over seasons 2010–2025. True talent rises 4% a year to age 26, then falls 5% a year. Players below a threshold leave the league (survivor bias).

```python
def test_curve_shape_and_survivor_correction():
    curves = age_curves(*_synthetic_aging())
    c = curves[(curves.stat == "goals") & (curves.position == "F")].set_index("age")
    assert c.loc[22, "delta_uncorrected"] > 0 and c.loc[31, "delta"] < 0
    assert c.loc[33, "delta"] < c.loc[33, "delta_uncorrected"]   # correction makes old age harsher

def test_missing_birth_date_and_undrafted():
    panels, players, rel = _synthetic_aging()
    players.loc[players.index[:5], "birth_date"] = None
    out = age_curves(panels, players, rel)
    assert len(out) > 0 and np.isnan(age_on(20232024, None))
```

- [ ] **Step 2: Run them; they should fail.** Run `.venv/Scripts/python -m pytest tests/test_study_age.py -q`. **Step 3:** implement. **Step 4:** run them; they should pass (2 passed). **Step 5:** commit with `git commit -m "feat: age curves with survivor correction"`.

### Task 6: Rest-of-season validation

**Files:**
- Create: `fhdb/study_validate.py`, `tests/test_study_validate.py`

**Interfaces:**
- Consumes: the panels (rink-adjusted), `STATS`, `run_reliability`, `age_curves`, `shrink`, `age_on`, `players`.
- Produces:
  - **`SKATER_CUTS = (10, 20, 30, 41, 60)`**, `GOALIE_CUTS = (5, 10, 20, 30)`, `REMAIN = {"skater": 20, "goalie": 10}`
  - **`fit_constants(panels, players, seasons: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]`**
    - Returns (rel, pers, age) fitted on `seasons` only.
    - It is a module-level function, so tests can monkeypatch it.
  - **`validate(panels, players, completed: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]`**
    - Returns `(ros_validation, skipped, pp_moves)`.
    - `pp_moves` columns: `season, player_id, cut, first_share, rest_share`. It lists every eligible skater-season where |rest_share − first_share| > 0.20, the role changes the spec asks the report to show.
    - `ros_validation` columns: `stat, position, cut, method, rmse, mae, n`.
    - `skipped` columns: `season, position, cut, reason`.
    - For each target S in `completed[1:]`, it calls `fit_constants(panels, players, [s for s in completed if s != S])`.
    - Eligible players' first-c games are ordered by date.
    - **Methods:**
      - `raw` = N_c / D_c.
      - `last_season` = `shrink(N_prev, D_prev, μ, K)`, using the most recent prior season with ≥ 10 GP. Players with none are evaluated on μ.
      - `shrunk`:
        - prior_mean = μ + ρ·(last_season − μ) + age delta at the player's age; no prior season gives μ.
        - prior variance = σ²·(1 − ρ²·D_prev / (D_prev + K)), or σ² with no prior season.
        - K_eff = noise_per_unit / prior variance, where noise_per_unit = K·σ².
        - estimate = `shrink(N_c, D_c, prior_mean, K_eff)`.
        - `# ponytail: most recent prior season only; step 4 can pool several`
    - **Target:** rest-of-season N / D.
    - **Errors:** RMSE and MAE weighted by rest-of-season D.
    - Cells with no eligible players at a cut go to `skipped`, with reason `"too few games"`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_shrunk_beats_raw_on_stable_talent():
    panels, players, completed = _synthetic_three_seasons()        # make_rate_panel-based, 3 seasons, rho 0.9
    val, _, _ = validate(panels, players, completed)
    v = val[(val.stat == "goals") & (val.cut == 10)].set_index("method")
    assert v.loc["shrunk", "rmse"] < v.loc["raw", "rmse"] and v.loc["shrunk", "rmse"] <= v.loc["last_season", "rmse"] * 1.02

def test_constants_never_fitted_on_target_season(monkeypatch):
    seen = []
    real = study_validate.fit_constants
    monkeypatch.setattr(study_validate, "fit_constants", lambda p, pl, s: seen.append(s) or real(p, pl, s))
    panels, players, completed = _synthetic_three_seasons()
    validate(panels, players, completed)
    assert seen and all(t not in s for t, s in zip(completed[1:], seen))

def test_short_season_cells_listed():
    panels, players, completed = _synthetic_three_seasons(games_last_season=48)
    _, skipped, _ = validate(panels, players, completed)
    assert ((skipped.season == completed[-1]) & (skipped.cut == 60)).any()
```

- [ ] **Step 2: Run them; they should fail.** Run `.venv/Scripts/python -m pytest tests/test_study_validate.py -q`. **Step 3:** implement. **Step 4:** run them; they should pass (3 passed). **Step 5:** commit with `git commit -m "feat: rest-of-season validation (LOSO)"`.

### Task 7: League equivalency and breakouts

**Files:**
- Create: `fhdb/study_prospects.py`, `tests/test_study_prospects.py`

**Interfaces:**
- Consumes: `career_seasons`, `players` (player_id, birth_date, position, draft_overall), the player panel, `season_values`, the `age_curves` output, `age_on`.
- Produces:
  - **`league_equivalency(careers, players, n_boot=500, seed=0) -> pd.DataFrame`**, with columns `league, position, factor, lo, hi, n_transitions, via, factor_incl_pre2010`.
    - Uses the Global Constraints rules.
    - `via` is `'direct'`, the intermediate league name, or `'none'`.
  - **`nhle_peak(careers, players, equiv) -> pd.Series`**: per player_id, the max over non-NHL seasons with ≥ 20 GP at age ≤ 20 of points/GP × factor. NaN if none.
  - **`breakout(panel, careers, players, equiv, age, rel) -> tuple[pd.DataFrame, pd.DataFrame]`**
    - Returns `(prospect_effect, prospect_model)`.
    - `prospect_effect` columns: `stat, tier, age, extra_delta, lo, hi, n`. Stats: `points_pg` (main) and `points`.
    - `tier = f"{draft_band}|{tercile}"`, where tercile is `low`, `mid`, `high` or `all` (collapsed). A NaN NHLe peak goes to `low`.
    - `prospect_model` columns: `stat, term, coef, se`, from OLS of the residual on `nhle_peak`, `log(draft_overall)` (undrafted = 300) and the current regressed value.

- [ ] **Step 1: Write the failing tests.**

```python
def test_direct_and_chained_factors():
    careers, players = _synthetic_careers()   # LX ppg × 0.4 → NHL (200 transitions); LY ppg × 0.5 → LX (80), LY → NHL only 10
    e = league_equivalency(careers, players).set_index(["league", "position"])
    assert abs(e.loc[("LX", "F"), "factor"] - 0.4) < 0.04 and e.loc[("LX", "F"), "via"] == "direct"
    assert abs(e.loc[("LY", "F"), "factor"] - 0.2) < 0.03 and e.loc[("LY", "F"), "via"] == "LX"

def test_unreachable_league_has_no_factor():
    careers, players = _synthetic_careers(extra_isolated_league="LZ")
    e = league_equivalency(careers, players).set_index(["league", "position"])
    assert np.isnan(e.loc[("LZ", "F"), "factor"]) and e.loc[("LZ", "F"), "via"] == "none"

def test_elite_tier_breaks_out():
    effect, _ = breakout(*_synthetic_breakout())   # top draft band + high NHLe improve +0.10 ppg beyond the age curve
    top = effect[(effect.stat == "points_pg") & effect.tier.str.startswith("1-10|high")]
    assert 0.05 < top.extra_delta.mean() < 0.15
```

- [ ] **Step 2: Run them; they should fail.** Run `.venv/Scripts/python -m pytest tests/test_study_prospects.py -q`. **Step 3:** implement. **Step 4:** run them; they should pass (3 passed). **Step 5:** commit with `git commit -m "feat: NHLe league equivalency and breakout study"`.

### Task 8: Goalie findings

**Files:**
- Create: `fhdb/study_goalies.py`, `tests/test_study_goalies.py`

**Interfaces:**
- Consumes: `goalie_game_panel` and `team_game_panel`.
- Produces **`goalie_findings(gpanel, tpanel, completed) -> pd.DataFrame`**, with columns `finding, position, cut, value, detail`. Findings:
  - **`wins_team_share`**
    - Data: goalie-seasons with ≥ 5 starts.
    - Model: OLS of wins/start on (team GF − team xGA) per start over his starts, and his GSAx per start.
    - value = R²_team / (R²_team + R²_goalie), where each R² comes from a single-regressor fit.
    - detail gives both R² values and the joint R².
  - **`shutout_pseudo_r2`**
    - Logistic regression (scipy minimize) of game-level shutout on xga and the goalie's season sv%.
    - value = McFadden R².
    - detail = the K_split of the per-goalie residual shutout rate.
  - **`start_share_stability`**, per cut in GOALIE_CUTS:
    - start share = starts / team games over his team's games in the season.
    - value = correlation of the first-c share with the rest-of-season share.
  - **`starter_lost_job`**, per cut:
    - Among goalies with share > 0.5 over the first c team games, the fraction with rest-of-season share < 0.5.

- [ ] **Step 1: Write the failing test.**

```python
def test_team_driven_wins_detected():
    g, t, completed = _synthetic_goalies(goalie_effect=0.0)   # wins depend only on team strength
    f = goalie_findings(g, t, completed).set_index("finding")
    assert f.loc["wins_team_share", "value"] > 0.8
```

- [ ] **Step 2: Run it; it should fail.** Run `.venv/Scripts/python -m pytest tests/test_study_goalies.py -q`. **Step 3:** implement. **Step 4:** run it; it should pass (1 passed). **Step 5:** commit with `git commit -m "feat: goalie team-vs-goalie findings"`.

### Task 9: Orchestration, tables, report, `fhdb study`

**Files:**
- Create: `fhdb/study.py`, `tests/test_study.py`
- Modify: `fhdb/cli.py` (add a `study` subcommand with `--db` and `--out`, default `data/study-report.md`; exit 2 on `StudyError`), `README.md`

**Interfaces:**
- Consumes: all of the above.
- Produces:
  - `study.StudyError(Exception)`.
  - **`analyse(panels: dict[str, pd.DataFrame], players: pd.DataFrame, careers: pd.DataFrame, completed: list[int]) -> dict[str, pd.DataFrame]`**
    - Keys: `rink_bias, stat_reliability, stat_persistence, ros_validation, ros_skipped, pp_share_moves, age_curve, league_equivalency, prospect_effect, prospect_model, goalie_findings`.
    - Order: rink factors → rink_adjust → reliability → age → validation → prospects → goalies.
  - **`run(db_path, out, today) -> dict[str, pd.DataFrame]`**
    - Checks the guards: `StudyError("need 5 completed seasons, have N")` and `StudyError("xg_shots missing seasons: [...]")`.
    - Builds the panels, calls `analyse`, replaces each table in the DB, and writes the report.
  - **`report(tables) -> str`**:
    1. **Plain-language summary.** For each stat in `goals, assists, sog, ppp, hits, blocks, sh_pct, sv_pct, pp_share, wins_ps`, one sentence: "*{stat}* ({position}) is half signal after ~{K converted to games} games; year-to-year talent carry-over ρ = {rho}". K converts to games via the median den per game for that stat.
    2. The validation scoreboard: shrunk vs raw vs last_season, with the cells where shrunk loses listed.
    3. One section per table, followed by the `ros_skipped` list and any flags.

- [ ] **Step 1: Write the failing tests.**

```python
def test_analyse_end_to_end_synthetic():
    out = analyse(*_synthetic_everything())   # small panels from study_synth + careers/players
    for k in ("rink_bias", "stat_reliability", "stat_persistence", "ros_validation", "age_curve",
              "league_equivalency", "prospect_effect", "goalie_findings"):
        assert k in out and len(out[k]) > 0, k
    assert {"F", "D", "G", "team"} <= set(out["stat_reliability"].position)

def test_refuses_with_too_few_seasons(tmp_path):
    db = fixture_db(tmp_path, [2023020007])
    with pytest.raises(StudyError, match="need 5 completed seasons"):
        run(db, tmp_path / "r.md", date(2026, 11, 14))
```

- [ ] **Step 2: Run them; they should fail.** Run `.venv/Scripts/python -m pytest tests/test_study.py -q`. Expected: ImportError.
- [ ] **Step 3: Implement `analyse`, `run`, `report`, the CLI subcommand and the README rows.**
- [ ] **Step 4: Run the whole suite; it should pass.** Run: `.venv/Scripts/python -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Real run, once the backfill is done.**
  - Run: `.venv/Scripts/fhdb build && .venv/Scripts/fhdb xg && .venv/Scripts/fhdb study && head -60 data/study-report.md`.
  - Expected: the report exists, and every stat has a reliability row and validation rows.
  - Put the headline findings in `docs/api-notes.md` under "Stability study".
  - If the backfill isn't finished, the command prints the one-line `StudyError`. Record that, and do the real run once the backfill lands.
- [ ] **Step 6: Commit.** Run `git add fhdb/study.py fhdb/cli.py tests/test_study.py README.md docs/api-notes.md`, then `git commit -m "feat: fhdb study orchestration and report"`.
