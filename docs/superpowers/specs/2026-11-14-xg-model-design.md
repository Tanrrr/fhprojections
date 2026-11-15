# Expected-goals (xG) model: design

Status: Draft 2026-11-14 (builder check done)
Step 2 of 4 (database → **own xG model** → metric study → ROS projections). Builds on `fhdb` (spec `2026-11-14-hockey-database-design.md`).

## Why

The ROS projection model (step 4) needs individual and team xGF and xGA that we trust and can explain. The user suspects MoneyPuck overvalues some kinds of shot and undervalues others. This step builds our own shot-quality model from public NHL data, compares it with MoneyPuck shot by shot on held-out seasons to find where the two disagree and which is right, and adds a layer that credits shooters and goalies for skill, because "goalies are people too".

## Goals

1. **Base xG.** Every unblocked shot gets a goal probability from a gradient-boosted tree model, scored **out of sample**: the season being scored is never in that model's training data.
2. **Flurry-adjusted xG.** Rebound chains are discounted so that a scramble doesn't count as several independent chances, as MoneyPuck does. Player and team totals use this version.
3. **Shooter and goalie layer.**
   - Shooter finishing skill and goalie saving skill are estimated on top of base xG and pulled toward league average in proportion to sample size.
   - Outputs: goalie goals saved above expected (GSAx), shooter goals above expected, and a per-shot skill-adjusted xG.
4. **MoneyPuck comparison report.** On the shots matched in `shot_compare`, report which model predicts better overall and within each slice, with uncertainty, so that "MoneyPuck misjudges X" is a claim backed by evidence.

## Non-goals

- Screens, goalie position or sightlines, and pass data. They aren't in public data; the user decided to stick to public data. Approximations are listed under Features.
- Live, in-game scoring and any UI.
- Heavy hyperparameter search. A small grid with early stopping is enough.
- Deciding which skill windows predict the future. That is step 3; this step only produces the estimates.

## Anti-goals (failure even if it "works")

- **Beating MoneyPuck through leakage.** This includes:
  - training on the season being scored
  - using post-shot information: `miss_reason`, `is_block_location`, whether the shot generated a rebound, the goalie's save outcome
  - tuning on the test seasons
- **Calling noise a finding.** Slice differences must carry confidence intervals resampled by game, not by shot.
- **A goalie or shooter layer that rewards hot streaks.** Without shrinkage, a 20-shot sample reads as skill.

## Constraints

- Data comes from `data/fhdb.duckdb` only: tables `shots`, `events`, `games`, `players`, `moneypuck_shots`, view `shot_compare`. No new data sources.
- Seasons available: 2023-24 and 2026-27 now; 2010-11 through 2025-26 arrive over about 16 h (newest first). The pipeline must run on whatever seasons exist and improve as more arrive. It needs at least 2 complete seasons.
- New dependency: `lightgbm` (it brings numpy and scipy). Nothing else new.
- Same conventions as fhdb:
  - DuckDB tables are replaced, not appended.
  - Commands live under the `fhdb` CLI.
  - Tests only where they cover an important flow (user preference: avoid unit tests unless necessary).

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | Gradient-boosted trees (LightGBM) | Most accurate and the method the strong public models use (MoneyPuck, Evolving-Hockey, TopDownHockey). It finds interactions such as tip-ins being worth much more near the crease. Not readable as a formula; explanations come from the slice comparison. |
| B | Logistic regression on hand-built features | Readable coefficients, but misses interactions we don't hand-code, so it is weaker evidence against MoneyPuck. |
| C | Both, keep the better one | About double the work for the same deliverable. |

User chose A, built ourselves: our features, training and evaluation, with LightGBM as the tree engine.

## Which shots are in

- **Unblocked shot attempts:** `shots.type IN ('goal', 'shot-on-goal', 'missed-shot')`.
- **Excluded:**
  - **Blocked shots.** Their location is the block, not the shot, and MoneyPuck has none.
  - **Shootout attempts.**
  - **Penalty shots:** strength `1v0`.
  - **Awarded goals:** a goal with `shot_type IS NULL`. They aren't shots.
- **Empty-net shots** are scored with an `empty_net` feature. The report shows results with and without them, because they inflate any model's apparent accuracy.
- **Game types:** regular season and playoffs, with `is_playoff` as a feature.

## Features (pre-shot information only)

From `shots` and `events`, plus derived values:

- **Location:**
  - arena-adjusted distance and angle, plus x and y rebuilt from them (below). *(My call: raw x and y aren't features, because the trees could rebuild the unadjusted distance from them and undo the arena correction.)*
  - `off_wing`
  - `shooter_hand`
- **Shot type:** wrist, snap, slap, backhand, tip-in, deflected, wrap-around, bat, between-legs, poke, cradle, and unknown.
- **Previous event** (from `prev_*`):
  - type and whether it was by the same team
  - time since (`prev_dt`) and distance from (`prev_dist`) the previous event
  - **speed** = `prev_dist / max(prev_dt, 1)`
- **Pre-shot movement proxies** (the public stand-in for passes):
  - **Lateral movement:** `|y − prev_y|`. A cross-ice puck move just before the shot approximates a cross-slot pass.
  - **Rebound:** the previous event is the same team's unblocked shot within 3 s.
  - **Rebound angle change:** `|angle − prev_angle|` for rebounds, with angle measured as in `fhdb.shots`.
  - **Rush:** the previous event was in the neutral or defensive zone (relative to the shooting team), or by the other team in its offensive zone, within 4 s.
  - **Crossed the slot centre-line:** the previous event and the shot are on opposite sides of `y = 0`, within 3 s.
- **Game state:**
  - the shooting team's strength (skaters for and against)
  - `empty_net`
  - `score_diff` (capped at ±3)
  - period (OT separate)
  - game seconds
  - `is_playoff`
- **Not features:**
  - `miss_reason` and `is_block_location` (post-shot)
  - shooter or goalie identity (that's the skill layer, kept separate so base xG is "an average shooter against an average goalie")
  - season (see Season drift)

### Arena adjustment (Schuckers–Curro CDF matching)

Some rinks' scorers record shots consistently closer or farther than others.

1. For each home rink and season, take the **away team's** shot distances in that rink and the away teams' shot distances in all other rinks.
2. Map each distance in the rink through that rink's empirical CDF onto the inverse CDF of the other rinks.
3. Rebuild x and y along the original angle.

Use away-team shots only so that home-team quality doesn't bias the adjustment. Rink = `games.home_id` per season; a venue column exists if a team moved.

Report the adjustment per rink, as the median distance shift in feet, so outliers are visible.

## Training and scoring

- **Leave-one-season-out:**
  - For each completed season S, train on all other completed seasons and score S.
  - The current (in-progress) season is scored by a model trained on all completed seasons.
  - Every stored xG is therefore out of sample.
- **Early stopping and tuning:**
  - Inside each training set, hold out its most recent season for early stopping and a small grid (num_leaves, learning rate, min_data_in_leaf).
  - Pick one parameter set from the first fold and reuse it for all folds, for speed. The builder may refit per fold if it's cheap.
- **Model files:** `data/models/xg/<version>/fold_<season>.txt` (LightGBM text format), plus `features.json` listing feature order.
- **Version:** `model_version` = date plus short hash of the feature list and params, stored on every output row.

### Season drift

Shooting percentage changes from season to season (equipment rules, era). The base model has no season feature, so it can't memorise eras.

*(My call, so that no season's own goals leak into its xG:)*

- **`xg`:** the raw out-of-sample probability. It is used for the MoneyPuck comparison and all per-shot metrics.
- **`xg_cal`:** `xg` with a one-parameter logit-intercept shift. The shift is the one that makes the **prior season's out-of-sample `xg`** sum to that season's goals; the prior season's xg is itself out of sample, so the shift is a genuine forecast of drift.
  - The earliest season in the database gets no shift (`xg_cal = xg`).
  - The in-progress season uses the shift fitted on the last completed season.
  - Flurry totals and the skill layer use `xg_cal`.
- **Report:** per season, Σxg, Σxg_cal and goals.
- **Drift check is reported, not pass/fail.** It is flagged when |Σxg_cal / goals − 1| > 3%.

## Flurry adjustment

Within a rebound chain of the same team's unblocked shots, each ≤ 3 s after the previous one:

> `xg_flurry_n = xg_cal_n × Π_{k<n} (1 − xg_cal_k)`

The first shot keeps its own xG. Totals for players and teams use `xg_flurry`; per-shot evaluation uses `xg`.

## Shooter and goalie layer

Fit on all scored shots, excluding empty net:

> `logit P(goal) = logit(xg_cal) + β_shooter + γ_goalie`

- `logit(xg)` is a fixed offset.
- `β` and `γ` get an L2 (ridge) penalty, which shrinks a skill estimate toward 0 (league average) in proportion to its sample size. This is equivalent to random effects in a mixed model.
- **Penalties:** one λ for shooters and one for goalies. They are chosen once by log loss on the most recent completed season, with skills fitted on the seasons before it (decay-pooled), and then reused for every window. *(My call.)*
- **Implementation:** penalized logistic regression with an offset, using scipy L-BFGS over sparse one-hot columns. No new dependency.

**Windows:** fit per season, and pooled across all seasons with exponential decay weights (half-life 1 season, relative to the latest season). Step 3 decides which window predicts best.

**Outputs:**

*(My call: each skill uses only its own term, so a shooter's figure isn't inflated or deflated by the goalies he happened to face, and the same for goalies.)*

- **`shooter_skill`** (player_id, window): `window` is `'<season>'` or `'pooled'`. Columns: `n_shots`, goals, Σxg_cal, β, and shrunk goals above expected = Σ(sigmoid(logit xg_cal + β) − xg_cal).
- **`goalie_skill`** (player_id, window): same windows. Columns: `n_shots`, GA, Σxg_cal, γ, and shrunk GSAx = Σ(xg_cal − sigmoid(logit xg_cal + γ)) over shots faced.
- **Per-shot `xg_adj`** = sigmoid(logit(xg_cal) + β + γ), using the **pooled** window.

These are descriptive and in-sample for the season they were fit on. Step 3 tests whether they predict.

## MoneyPuck comparison

- **Shots:** `shot_compare` matches, minus the exclusions above. MoneyPuck's own xG is `moneypuck_shots.xGoal`.
- **Caveat to state in the report:** MoneyPuck's historical xG may be in-sample (their model may have trained on those seasons). That biases the comparison in their favour, so any win of ours is conservative.
- **Overall metrics, per season and pooled:**
  - log loss
  - AUC
  - Brier score
  - calibration: 10 bins of predicted xG, mean predicted vs observed goal rate, for both models
- **Slices.** For each slice report shots, goals, Σ our xG, Σ MP xG, and observed / Σ xG for each model, with 95% CIs from 1,000 bootstrap resamples **by game**. Slices:
  - shot type
  - distance band (0–10, 10–20, 20–30, 30–45, 45+ ft)
  - angle band
  - rebound vs not
  - rush vs not
  - off-wing vs strong side
  - strength (5v5, PP, SH, empty net)
  - lateral-movement band
  - score state
  - period
- **Disagreement table:** slices where the two models' totals differ by more than 10% *and* the CIs of observed/xG don't overlap. These are the headline findings.
- **Biggest single-shot disagreements:** the top 50 shots by |our xg − MP xg|, with game, time and a description, so the user can check them on video.

## Outputs

- **DuckDB tables (replaced each run):**
  - `xg_shots` (game_id, event_id, season, xg, xg_cal, xg_flurry, xg_adj, fold, model_version)
  - `shooter_skill`
  - `goalie_skill`
  - `arena_adjust` (home_id, season, n, median_shift_ft)
- **Report:** `data/xg-report.md` with model metrics, calibration, drift, the arena table, the slice and disagreement tables, and top disagreements.
- **CLI:**
  - `fhdb xg` trains, scores, and fits skills.
  - `fhdb xg-report` writes the report.
  - Both are idempotent and fail clearly if fewer than 2 completed seasons exist.
  - **Completed season** *(my call)*: a season in which every game in `games` (regular season and playoffs) is final and its last game is more than 14 days ago (the fhdb re-fetch window). Today only 2023-24 qualifies; 2025-26 arrives early in the backfill, so no special pre-backfill mode is needed.

## Success criteria

1. Every included unblocked shot in the database has exactly one out-of-sample `xg`.
2. Per-season drift (Σxg_cal vs goals) is reported, and seasons outside ±3% are flagged.
3. On matched shots, the report states our log loss and AUC versus MoneyPuck's with no leakage. We hope to be at least as good, but the report is honest either way.
4. The disagreement table exists with game-level CIs. Each finding names the slice, the direction (MP over or under), and its size.
5. Rebuilding with more seasons needs no code change.

## Left to the builder

- Exact LightGBM grid values and early-stopping patience.
- How rebound and rush thresholds are coded (the windows above are fixed).
- Bootstrap implementation (vectorised by game is fine).
- Report formatting.
- Whether per-fold refitting of hyperparameters is affordable.
