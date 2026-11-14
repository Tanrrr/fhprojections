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

Daily in-season routine:

```bash
fhdb fetch --since-last && fhdb build --season 20262027 && fhdb validate
```

## Tables

`games`, `events`, `shifts`, `event_on_ice`, `player_games`, `goalie_games`, `shots`, `players`, `official_totals`, `moneypuck_shots`, view `shot_compare`, `build_errors`.

## Coverage found

Coordinates, situation codes and shift charts are present back to 2010-11. The rink-side field (`homeTeamDefendingSide`) only exists from ~2019-20, so older games infer attack direction per period from shot locations (verified identical to the field on modern games). Details: `docs/api-notes.md`.
