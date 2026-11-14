# Hockey Event & Player-Game Database — Design

**Date:** 2026-11-14
**Status:** Approved 2026-11-14
**Step 1 of 4:** database → own xG model → metric study → ROS fantasy projection model. Each later step gets its own design.

## Intent

An internal, personal tool. The end goal is a rest-of-season (ROS) fantasy hockey projection model that works with any standard points-league scoring and outputs a *range* of outcomes per player, not a single number. Before modelling anything, the owner wants:

1. **A custom expected-goals (xG) model** built from raw public data, so it can be compared shot-by-shot with MoneyPuck. The working hypothesis is that MoneyPuck over-values some shot types and under-values others.
2. **A study** of which individual and team metrics (individual xGF, shot rate, blocks, hits, TOI, PP role, linemates, team xGF) are repeatable skill and which are noise, and how well each predicts future fantasy production.

Both need a clean, rebuildable historical database. That database is what this doc covers.

## Goals

- Every NHL play-by-play event since **2010-11** (regular season + playoffs, flagged), with rink coordinates normalized so the shooting team always attacks the same net.
- A **shot table** of all shot attempts (goals, shots on goal, misses, blocks), carrying the raw context an xG model needs: previous event (type, location, team, time gap), strength state, score state, empty net, shooter handedness, and shot type.
- **Who was on the ice** for every event, from shift charts. This is needed for on-ice xGF/xGA, linemates and PP unit.
- A **player-game table**: one row per player per game, with TOI split into total/EV/PP/SH, goals, primary and secondary assists, PPG/PPA/SHG/SHA, shots, shot attempts, blocks, hits, PIM, faceoffs, +/-, plus the top-2 even-strength linemates by shared TOI. Goalies get a separate goalie-game table: TOI, shots against, saves, GA, decision, shutout.
- A **players table**: id, name, birthdate, position, handedness, height/weight, and draft year/round/pick. Birthdate and draft data feed the later age-curve and prospect work.
- **MoneyPuck's public shot data** imported unchanged into its own table, joined to our shots on a shot key, used only for comparison.
- **Daily in-season updates** that only fetch games not yet stored.

## Non-goals (this step)

- Building the xG model itself. That's step 2. This step stores raw inputs and simple geometry (distance, angle), not engineered features.
- Pass, zone-entry or any hand-tracked data. The owner decided on public data only.
- Projections, fantasy scoring, UI or dashboards.
- Scraping Natural Stat Trick or Evolving-Hockey.
- Prospect and junior-league data (NHLe). That's deferred to the projection step.

## Anti-goals (would count as failure even if it runs)

- **Silently inheriting MoneyPuck's cleaning choices.** Our shot table must come only from NHL source data. MoneyPuck's values live only in the comparison table.
- **Data that can't be rebuilt.** Every derived table must regenerate from the cached raw JSON with no network calls.
- **Totals that don't match official numbers.** Player-season goals, assists, shots and TOI must reconcile with NHL official totals. Any mismatch must be reported, not hidden.
- **Making up missing data.** If shifts are missing for a game, its on-ice fields stay null and the game is listed in a coverage report. They are never estimated.

## Constraints

- Free public sources only: the NHL API (`api-web.nhle.com` for schedule, play-by-play, boxscores and player landing pages; `api.nhle.com/stats/rest` for shift charts) and MoneyPuck's downloadable shot CSVs.
- Be polite to the API: throttle requests (~1/sec), retry with backoff, and cache raw responses on disk. Re-fetch only within the window described under Raw cache.
- Runs on one Windows machine. No server.

## Approaches considered

1. **Ingest raw from the NHL API ourselves, with MoneyPuck joined only for comparison. CHOSEN.** Our xG features come from raw events, so we don't inherit MoneyPuck's cleaning, and that independence is the point of the comparison. Shift data gives on-ice context. Cost: we handle the API's quirks ourselves (coordinate direction, older-season gaps).
2. **Use MoneyPuck's shot CSV as the base.** Fastest route, but our model would sit on their location fixes and feature definitions, which undermines the over/under-valuation research.
3. **Fork an existing open-source scraper (e.g. hockey_scraper).** Several broke with the NHL's 2023 API change. Fixing someone else's scraper is likely slower than a small purpose-built one.

The owner picked approach 1.

## Decided design

**Stack (my call):** Python, DuckDB as the single local database file, and raw API responses cached as gzipped JSON per game. Small CLI commands: `fetch` (season, or "since last run"), `build` (rebuild all tables from the cache), `validate` (reconciliation and coverage report).

**Layers:**
1. **Raw cache:** `data/raw/{season}/{game_id}/{pbp,shifts,boxscore}.{fetched_at}.json.gz`, plus player landing pages. Existing files are never overwritten. A re-fetch writes a new dated version only if the content changed, and builds read the latest version of each file. *(My call. The NHL corrects scoring and TOI after games, and shift charts can show up hours or days late.)*
   - **Re-fetch rule for `fetch` (my call):** besides new games, re-fetch every game from the last 14 days, plus any game in the current season still missing shifts.
   - **`validate`** checks recent games against the latest cache and labels each mismatch as either "stale cache (inside the re-fetch window)" or "derivation error".
2. **Core tables** (rebuilt from the cache): `games`, `players`, `events`, `shifts`, `event_on_ice` (the skater and goalie ids for each team at each event), `player_games`, `goalie_games`.
3. **Analysis tables:** `shots` (all attempts plus context columns), `moneypuck_shots` (raw import) and `shot_compare` (join of the two).

**Key data rules:**
- Coordinates are normalized so the shooting team always attacks +x. Use the play-by-play's defending-side field where it exists. Otherwise infer it per period from where that team's shots cluster.
- Game time is stored as `game_seconds` (elapsed) so time gaps between events are simple subtraction.
- Strength state (5v5, 5v4, 4v4, 6v5, ...) comes from the play-by-play situation code and is checked against on-ice counts from shifts.
- EV/PP/SH TOI is computed from shift overlaps with strength-state intervals, then reconciled with the boxscore TOI.

**Validation (serves as the main test suite; the owner prefers minimal unit tests):**
- Player-season G/A/SOG/TOI match NHL official season totals, with mismatches listed.
- Our shot counts per game match MoneyPuck's within a small tolerance, with outliers listed.
- Coordinate sanity: goals cluster near the attacked net in every season.
- A coverage report per season: games missing shifts, games missing coordinates.

## Left to the builder

- Exact endpoint URLs and response shapes. Verify how far back each endpoint (especially shift charts and coordinate fields) has usable data, and report real coverage. If 2010-11 isn't usable, start at the first season that is and say so.
- Join key between our shots and MoneyPuck's (likely game id + period + game time + shooter, with tolerance).
- Table column details beyond those listed, schema layout, and module boundaries.
- Throttle and retry tuning.
- How to handle known API oddities (duplicate events, penalty-shot and shootout events). Exclude shootouts from shot analysis but keep them in the event log, flagged.
