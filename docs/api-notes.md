# NHL API notes (probed 2026-11-14)

- Season game list: `api.nhle.com/stats/rest/en/game?cayenneExp=season=YYYYYYYY` works; returns all game types (filter gameType 2/3). Fields: id, gameDate, gameType, gameStateId, homeTeamId, visitingTeamId, scores.
- Coordinates (`xCoord`/`yCoord`) present on all shot events back to 2010-11.
- `homeTeamDefendingSide` is **absent before ~2019-20** and only partially present in 2019-20 → per-(period, team) inference needed.
- `situationCode` (away goalie, away skaters, home skaters, home goalie) present on nearly all events back to 2010-11.
- Shift charts populated back to 2010-11. `typeCode` 517 = shift, 505 = goal marker rows (drop).
- Blocked shots: in every probed season (2010, 2012, 2015, 2019, 2023) `eventOwnerTeamId` = **shooting** team. Shooter team is still taken from `rosterSpots` per plan.
- Boxscore skater stats have `toi`, goals, assists, sog, hits, blockedShots, pim, plusMinus, powerPlayGoals — **no PP/SH TOI**, so EV/PP/SH split must come from shifts.
- Boxscore goalies: shotsAgainst, saves, goalsAgainst, toi, decision, starter, plus per-strength shots-against strings.
- First season with usable shifts + coordinates: **2010-11** (as specified).

## 2023-24 full-season validation (2026-11-14)

- **Official totals: 0 mismatched player-seasons** after two fixes:
  - *Awarded goals* (e.g. a breakaway foul with the net empty) appear in play-by-play as `goal` with no `shotType`. They count as goals but not as shots (18 in 2023-24). `player_games` no longer credits them as sog/attempts. They are still rows in `shots`, so the xG step must filter `shot_type IS NOT NULL`.
  - *Shift charts occasionally over-count* a player (game 2023020687: +150–210 s for several players; elsewhere single players +25–33 s). `player_games.toi` now takes the official boxscore TOI, and the shift-derived EV/PP/SH split is rescaled to it.
- **MoneyPuck:** 99.61% of our unblocked shots match one-to-one. Only game 2023020272 differs in count by more than 2 (88 vs 85).
- **Coordinates:** 97.9% of goals at x > 0; no goals without coordinates.
- **Shifts:** 1 game has an unusable chart (TOI split null); 1 game (2023020687) has more than 5% of events where shift on-ice counts disagree with situationCode (7.2%).

## 2024-25 / 2025-26 validation (2026-11-14)

Two more official-totals rules, now 0 mismatches across 2023-24 → 2026-27:
- **Penalty-shot goals keep the strength they were awarded at.** During a penalty shot situationCode reads 1v0, but a penalty-shot goal scored while killing a penalty is officially a shorthanded goal. `player_games` uses the situation of the last non-penalty-shot event.
- **Dressed but didn't play (TOI 00:00) is not a game played.** These skaters are dropped from `player_games`, matching official GP (and what we already did for goalies).

## xG model, first results (2026-11-14, model 20261114-98e86c7)

Trained leave-one-season-out on 2023-24 → 2025-26 (2026-27 scored by all three). 385,678 shots matched with MoneyPuck. Full report: `data/xg-report.md`.

- **Overall (pooled):** log loss 0.2152 vs MoneyPuck 0.2183; AUC 0.789 vs 0.783. Ours is better in 2024-25 and 2025-26, about equal in 2023-24, slightly worse in the 2026-27 sample so far.
- **Calibration:** ours is within about 1 point per decile. MoneyPuck's top decile predicts 31.1% against 24.3% observed, and its middle deciles under-predict.
- **Where MoneyPuck disagrees** (goals / Σxg; 1.0 = right):
  - It **overrates** rebounds (0.58), rush shots (0.47), tip-ins (0.78), deflections (0.79), backhands (0.88), pokes (0.70) and shots from 0–10 ft (0.81).
  - It **underrates** 20–30 ft (1.24) and 30–45 ft (1.20) shots, snap shots (1.14), 4v4/3v3/6v5 "other" strength (1.24) and OT (1.36).
  - Ours is within about 5% on all of these except tip-ins (0.89) and rush (0.85).
  - **Robustness:** every shot-type, distance, rebound and rush finding also holds when shots are binned by MoneyPuck's *own* measurements. Binning only on our covariates could otherwise favour our model. The exception is "poke", which MoneyPuck has no type for. MoneyPuck flags only 289 rush shots against our 9,633; on theirs it still overrates them (0.51).
- **MoneyPuck shotID restarts in the playoffs**, so (season, shotID) isn't unique. `shot_compare` now ranks per game. The match rate rose slightly (2023-24: 99.68%).
- **Drift:** in 2025-26 the NHL labelled more snaps and fewer wrist shots, and more tip-ins that scored less often. Our raw Σxg was +7.9% that season and xg_cal +5.5%, which the report flags. The prior-season shift helps less than hoped because drift flips sign from year to year.

## Stability study, first results (2026-11-15; 5 completed seasons, 2021-22 → 2025-26; after final-review fixes)

Full report: `data/study-report.md`.
- **K** is the exposure at which a stat is half signal and half luck. "Games" counts every game, including those with no exposure (no PP time, no shots).
- **ρ** is true-talent carry-over from one season to the next, estimated by method of moments on talent covariance.

- **Fastest to trust:**
  - hits (about 1–2 games, rink-adjusted; ρ 0.94)
  - shots on goal (about 8 games; ρ 0.91–0.93)
  - blocks (11–13)
  - PP share: the role is set almost immediately, with ρ about 0.9. In-season promotions are still not predictable (see `pp_share_moves`).
- **Slow:**
  - assists (about 20 games)
  - goals (F about 33, D about 54)
  - PPP (F about 71, D about 142, but ρ 0.84)
  - shooting % (F about 89 games / 162 shots, ρ 0.83; D about 200 games, where ρ is noisy and estimates above 1 are sampling noise)
  - goalie save % (about 42 starts / 1,200 shots; ρ only 0.46)
- **Goalie wins** are about 71% team by explained variance (R² 0.54 team vs 0.22 goalie). Shutouts are barely predictable (McFadden R² 0.05). Among goalies starting more than half of their team's first 10 games, 29% lose the job for the rest of the season.
- **Rest-of-season test:** the shrunk estimate wins or ties in 289 of 308 stat × cut cells. Most losses are tiny. Shorthanded points are the exception: shrinking loses in every shp cell, and its K looks too small (its signal doesn't carry over), so treat shp constants with caution.
- **Age (points/GP, F):** +0.056/season at 20, about 0 at 25, then −0.040 at 30 and −0.056 at 34. Completed seasons only; the survivor correction steepens old-age decline.
- **NHLe (F):**

  | League | Factor |
  |---|---|
  | KHL | 0.68 |
  | SHL | 0.54 (via AHL) |
  | AHL | 0.52 |
  | Liiga | 0.45 |
  | NCAA | 0.36 |
  | OHL | 0.29 |
  | WHL | 0.28 |
  | QMJHL | 0.20 (via AHL) |

  In line with published values.
- **Breakouts:** pre-NHL NHLe peak (age ≤ 20) predicts improvement *beyond* the age curve: +0.18 points/GP per NHLe point/GP (se 0.05). Better draft position does too: log-pick coefficient −0.018 (se 0.004).
- **Shots on goal now come from the boxscore.** Some goals are credited without a shot, for example pucks put in by a defender. 2021-22 had 18 player-seasons at +1.

## Projections backtest (2026-11-15; seasons 2022-23 → 2025-26, 500 sims, example scoring)

As-of points are the 20- and 41-game marks. Constants are fitted without the season being projected, and no future games are used. Full report: `data/projection-backtest.md`.

| Group, cut | Inside 10–90 range | Below p10 | Above p90 | Median error vs actual (model / pace / last season) |
|---|---|---|---|---|
| F, 20 | 64% | 19% | 17% | 34.6 / 39.1 / 42.9 |
| F, 41 | 71% | 14% | 15% | 23.2 / 24.1 / 30.4 |
| D, 20 | 68% | 16% | 16% | 29.7 / 34.5 / 38.9 |
| D, 41 | 75% | 11% | 14% | 19.9 / 20.1 / 26.9 |
| G, 20 | 50% | 37% | 13% | 47.2 / 50.7 / 54.0 |
| G, 41 | 54% | 34% | 13% | 29.8 / 29.0 / 37.8 |

- **Medians beat both baselines** everywhere except goalies at 41 games, where model and pace are about even.
- **Skater misses are balanced.** A 3× talent-variance multiplier (the top of the grid) lifts held-out skater coverage to about 72–74%, and `fhdb project` applies it.
- **Goalies are a known weakness.** About a third finish below their floor, and widening barely helps (52% → 53%). The likely cause is goalie injuries and demotions, which the availability model doesn't cover for goalies: long stretches without starts are normal for backups, so the skater absence model can't be reused.
- **Fixes the backtest drove:**
  - Absences that run to the end of a season (demotions, season-ending injuries) now count.
  - Players who are out right now (3+ straight team games missed) start each simulated run still out.
  - Starters can lose the job.
  - Baselines are per team game.
