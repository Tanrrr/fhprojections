# fhprojections

Fantasy hockey research database: every NHL event, shot, shift, player-game and goalie-game since 2010-11, built from the public NHL API into a local DuckDB file, with MoneyPuck's shots alongside for comparison.

Step 1 of 4 (database → own xG model → metric study → ROS projections). Design: `docs/superpowers/specs/2026-11-14-hockey-database-design.md`.

## Setup

```bash
python -m venv .venv
.venv/Scripts/pip install -e .
```

## Commands

| Command | What it does |
|---|---|
| `fhdb fetch --season 20232024` | Download one season's games, player pages and MoneyPuck shots into `data/raw` |
| `fhdb fetch --all` | Every season, newest first (current → 2010-11). ~67k requests at 1/sec ≈ 19 hours; safe to stop and re-run (it skips cached games) |
| `fhdb fetch --since-last` | Current season: new games, last 14 days re-checked, games missing shifts retried |
| `fhdb build [--season S]` | Rebuild DuckDB tables (`data/fhdb.duckdb`) from the cache. No network |
| `fhdb validate` | Write `data/validation.md`; non-zero exit on derivation errors |
| `fhdb xg` | Train the out-of-sample xG model (needs 2 completed seasons), score every unblocked shot, fit shooter/goalie skill. Writes `xg_shots`, `shooter_skill`, `goalie_skill`, `arena_adjust`, `xg_drift`; models in `data/models/xg/<version>/` |
| `fhdb project` | Rest-of-season projections for every rostered player: 2,000 simulated seasons on the real remaining schedule, scored with `scoring.toml` (copy `scoring.example.toml`), with optional `overrides.toml` (injuries, forced PP role, exclusions). Writes `data/projections.md` / `.csv` and the `projections` table. `--rescore` re-ranks under a new scoring without re-simulating; `--as-of DATE` |
| `fhdb project-backtest` | Replays past seasons from their 20- and 41-game marks (constants fitted without that season, no future data), checks that the 10-90 range holds ~80% of actual outcomes and that medians beat pace / last-season baselines. If ranges miss, fits one variance multiplier per F/D/G (nested leave-one-season-out) that `fhdb project` then applies. Writes `data/projection-backtest.md` |
| `fhdb study` | Stability & predictiveness study (needs 5 completed seasons and `fhdb xg` run on them): per-stat stabilization K, year-to-year ρ, rest-of-season validation, age curves, NHLe and breakouts, rink scorer bias, goalie team-vs-goalie. Writes tables and `data/study-report.md` |
| `fhdb xg-report` | Write `data/xg-report.md`: drift, arena, our xG vs MoneyPuck overall/by slice with game-bootstrap CIs, disagreements |

Daily in-season routine:

```bash
fhdb fetch --since-last && fhdb build --season 20262027 && fhdb validate && fhdb xg && fhdb xg-report && fhdb project
```

## Tables

`games`, `events`, `shifts`, `event_on_ice`, `player_games`, `goalie_games`, `shots`, `players`, `official_totals`, `moneypuck_shots`, view `shot_compare`, `build_errors`.

xG (step 2, `docs/superpowers/specs/2026-11-14-xg-model-design.md`): `xg_shots` (`xg` raw out-of-sample, `xg_cal` drift-shifted, `xg_flurry` rebound-chain discounted, `xg_adj` shooter+goalie adjusted), `shooter_skill` / `goalie_skill` (per season and `pooled`; `gax` / `gsax` shrunk toward average), `arena_adjust`, `xg_drift`.

Study (step 3, `docs/superpowers/specs/2026-11-14-stability-study-design.md`): `stat_reliability` (K = exposure at which a stat is half signal), `stat_persistence` (ρ), `ros_validation`, `ros_skipped`, `pp_share_moves`, `age_curve`, `rink_bias`, `league_equivalency`, `prospect_effect`, `prospect_model`, `goalie_findings`; `career_seasons` (every league, from player pages) is written by `fhdb build`.

## Coverage found

Coordinates, situation codes and shift charts are present back to 2010-11. The rink-side field (`homeTeamDefendingSide`) only exists from ~2019-20, so older games infer attack direction per period from shot locations (verified identical to the field on modern games). Details: `docs/api-notes.md`.
