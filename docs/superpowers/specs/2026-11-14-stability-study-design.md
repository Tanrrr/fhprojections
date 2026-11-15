# Metric stability & predictiveness study: design

Status: Draft 2026-11-14 (builder check done)
Step 3 of 4 (database → xG model → **stability study** → ROS projections). Uses the `fhdb` tables and the xG tables from step 2.

## Why

The rest-of-season projection model (step 4) has to decide two things for every number it uses:

- how much to believe it
- how hard to pull it back toward normal

A hot 15-game shooting percentage and a 15-game jump in shots per game are not equally real. This study measures, for every fantasy-relevant stat:

- how much of it is skill and how much is luck
- how fast it becomes trustworthy, within a season and across seasons
- how it changes with age
- for young players, how much their junior, minor-league and European record predicts a breakout

Step 4 then uses these outputs directly as its regression and blending constants.

## Goals

1. **Reliability per stat (core, approach B).** For each stat and position group, estimate:
   - the spread of true talent across players
   - the luck at a given sample size
   - the **stabilization constant K**: the sample (minutes, shots, games) at which luck equals talent spread, so that a regressed estimate is `(x·n + mean·K) / (n + K)`
2. **Year-over-year persistence.** How much true talent carries from one season to the next (ρ), separate from luck.
3. **Rest-of-season validation.** For cut points of 10, 20, 30, 41 and 60 games: does the shrunk estimate predict the rest of the season better than raw numbers or last season alone? This is the plain-language check behind every K.
4. **Goalies**, as their own track: save %, GSAx per shot, workload (start share), and how much wins, shutouts and goals against come from the goalie versus the team.
5. **Age curves.** Expected change by age for each stat family, corrected for survivor bias.
6. **Prospect breakouts.**
   - League-equivalency factors (NHLe) converting points in each league to NHL terms.
   - A test of whether pedigree (NHLe, draft position) predicts improvement beyond the age curve for young NHL players.
7. **Rink scorer bias** for hits, blocks, giveaways and takeaways. These are recorded very differently from arena to arena, which matters for fantasy categories and schedules.

## Non-goals

- Producing projections. That is step 4. This step produces the constants and the evidence for them.
- Prospects who have never played an NHL game. Our player pages exist only for NHL players. A non-NHL player's history can't be studied unless they later debut.
- Playoffs. They are a different context, so the study uses regular season only.
- Any new data source or new download. Everything comes from the database and the cached player pages.

## Anti-goals (failure even if it "works")

- **Validation leakage.** A K estimated on the same seasons it is then validated on would flatter itself. Validation uses leave-one-season-out: K and the priors are fitted without the season being predicted.
- **Survivor bias in age curves.** Players who decline fall out of the league, which makes old-age curves look too kind.
- **Treating game-to-game clumping as talent.** Points come in bunches within games, so a pure Poisson noise model understates luck and overstates talent. Every K is cross-checked against split-half reliability, and the two must roughly agree.
- **Cherry-picking.** Every stat on the list gets reported, including the boring and the inconvenient ones.

## Constraints

- **Seasons:** all built seasons. By the time this is built, that should be 2010-11 → 2026-27 once the backfill and build finish. The in-progress season is excluded from fitting; it can only be a prediction target in a later season.
- **xG:** stats that depend on xG need `fhdb xg` re-run on all seasons first. The study refuses to run if `xg_shots` is missing seasons that `games` has.
- **Tools:** same stack (DuckDB, pandas, numpy, scipy). No new dependencies.
- **Conventions:**
  - tables replaced on each run
  - commands under the `fhdb` CLI
  - tests only for important flows (user preference)

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | Correlation studies: split-half and first-N predicting the rest of the season | Classic and readable, but turning a correlation into "how much to regress a 23-game sample" is an extra, shaky step with uneven samples |
| **B (chosen)** | Empirical-Bayes shrinkage per stat: estimate the talent spread against luck and output K directly | Plugs straight into step 4 and handles any sample size. A bit more statistics. |
| C | Train a model predicting rest-of-season points and rank its inputs | Fast but a black box. Says *that* shots matter, not *how much to trust* them. Confused by stats that move together. |

**The user chose B.** A's split-half and first-N tests are kept as cross-checks and validation.

## Units and exposure

Each stat is modelled as events over an exposure.

| Kind | Stats | Exposure | Noise model |
|---|---|---|---|
| Rates | goals, primary assists, secondary assists, points, shots, ixG (individual xG, flurry-adjusted), hits, blocks, PIM, takeaways, giveaways, faceoff wins | minutes of TOI, by strength where relevant (EV, PP) | Poisson with overdispersion (below) |
| Proportions | shooting % (goals/SOG), finishing (goals − ixG per shot), faceoff %, IPP (points / on-ice GF), on-ice shooting %, goalie save % (all and 5v5), GSAx per shot | trials (shots, faceoffs, on-ice goals, shots faced) | beta-binomial |
| Role | TOI per game, EV/PP/SH TOI per game, **PP TOI share** (player PP minutes / team PP minutes), goalie **start share** | games | normal on per-game values |
| Team context | team xGF/60 and xGA/60 at 5v5, team PP minutes per game, team goals for and against per game, team shots against per 60 (for goalie saves volume) | team games | same machinery, team level |

**Position groups:** F, D and G. Rates are reported for EV, PP and all situations where that applies.

**Fantasy categories** are reported individually: goals, assists, points, PPP, SHP, SOG, hits, blocks, FOW, PIM, +/−, and for goalies wins, saves, GA, GAA, SV% and shutouts. No single scoring system is baked in.

+/− is included as reported. The expectation is that it barely stabilizes, which is itself useful.

**Composite categories** *(my call)*: every fantasy category gets reliability, persistence and validation rows, and none is skipped.

- **PPP and SHP** are rates over PP and SH minutes, with the same Poisson machinery.
- **+/−** can be negative, so it isn't Poisson. It gets K_split, ρ and validation only, with K_mom marked n/a.
- **Saves and GA** follow from shots-against volume (team context) and save %, which are both covered. They are validated as such.
- **GAA** is GA per 60, also validated.
- **Wins per start and shutouts per start** get K_split and validation rows. The shrunk prediction for them uses the team-plus-goalie model from the Goalies section.

**Sources** *(my call)*:
- Takeaways and giveaways come from `events`, because `player_games` has no columns for them.
- GSAx reliability uses game-level GA − xG faced, not the ridge-shrunk `goalie_skill` γ, because shrinking first would understate the talent spread.

## Methods

### Order of work *(my call)*

Rink bias (goal 7) is computed **first**. Player hits, blocks, giveaways and takeaways are rink-adjusted per game (dividing by the venue's shrunk factor) before their K, ρ, age curves and validation are estimated, so that a home-rink scorer habit doesn't look like talent. `stat_reliability` holds the adjusted versions of those four stats, and step 4 re-applies venue factors to its forecasts.

### Reliability: K per stat (goal 1)

**Unit of observation:** player-season, regular season only.

**Minimum samples:**
- skaters: at least 10 GP
- goalies: at least 5 starts
- teams: all

1. **Method of moments (per position group and season, then pooled across seasons).**
   - Estimate the observed between-player variance of the rate.
   - Subtract the expected sampling variance for each player's exposure. Use a **game-level overdispersion factor**: the variance of per-game counts divided by their mean, measured from the data. This inflates the Poisson noise so that goals bunching in games isn't mistaken for talent.
   - The remainder is the talent variance σ².
   - `K = mean · φ / σ²` for rates, where φ is the overdispersion. The beta-binomial equivalent is used for proportions.
2. **Split-half cross-check.**
   - Split each player-season into odd and even games.
   - Correlate the two halves and apply the Spearman–Brown correction to get the full-sample reliability r.
   - Implied `K = n̄ · (1 − r) / r`, where n̄ is the median exposure.
   - The two Ks are reported side by side. If they differ by more than a factor of 2, the report flags the stat as unreliable to model.

### Year-over-year persistence (goal 2)

For players with qualifying consecutive seasons, compute the raw correlation and divide by `sqrt(r₁ · r₂)` (each season's reliability). This gives the true-talent correlation ρ.

ρ tells step 4 how much last season's talent estimate is worth this season, separately from luck. A ρ well below 1 means talent itself moves, through role changes or aging. The age curve handles the systematic part; ρ captures the rest.

### Rest-of-season validation (goal 3)

For each target season S (leave-one-season-out: K, ρ and age curves are fitted on the other seasons), and each cut point c ∈ {10, 20, 30, 41, 60} games, take skaters with at least c + 20 GP. For goalies, the cuts are measured in starts: {5, 10, 20, 30} with at least c + 10 remaining.

Predict the rest-of-season per-game rate (or proportion) with:

- **raw:** first-c-games value
- **last season:** prior-season value, regressed with K
- **shrunk:** first-c-games value blended with a prior. The prior is the player's previous seasons, each regressed and carried forward by ρ and the age curve, or the position mean if there are none. The weights come from K.

Scoring:

- **Error:** exposure-weighted RMSE and MAE against the actual rest of the season.
- **Requirement:** the shrunk method should beat both baselines for every stat at every cut. Any stat where it doesn't is listed with a reason. That is a finding, not a failure.

**Role stats** (TOI per game, PP share, start share) get the same test. Role changes such as a promotion to PP1 are the hardest thing to see coming, so the report lists each player-season where the rest-of-season PP share moved more than 0.20 from the first c games. This is evidence for step 4's design, not a model.

### Goalies (goal 4)

- K and ρ for save % (all situations and 5v5) and for GSAx per shot (from `goalie_skill` per-season windows and shot-level xG).
- **Start share:** stability within a season, and how often the first-c-games starter loses the job.
- **Wins:** regress team wins per start on team goal differential per game (excluding this goalie's own GSAx) and the goalie's GSAx per game. Report the share of win variance explained by team versus goalie.
- **Shutouts:** the rate as a function of team xGA per game and the goalie's save %. Report whether shutouts are predictable beyond those two inputs.
- **Saves volume:** team shots against per 60, measured as team context.

### Age curves (goal 5)

Using the **delta method**: for each pair of consecutive seasons, take the change in the regressed rate between ages a and a + 1, weighted by the harmonic mean of the two exposures.

**Survivor bias correction** *(my call: no iteration)*:
- A player who drops out after age a (fewer than 10 GP the next season and no later return) gets an imputed next-season value of `min(value_a + uncorrected_delta(a), replacement)`.
  - The **uncorrected** curve supplies the delta, which avoids the circularity of needing the corrected curve to build itself.
  - Replacement level is the 10th percentile of qualifying player-seasons at that position and age band.
- Curves are reported **with and without** the correction, so its effect is visible.

**Age** is computed on 1 February of the season, from `players.birth_date`.

**Curves are produced for:**
- skaters: goals/60, primary points/60, shots/60, ixG/60, shooting %, hits/60, blocks/60, TOI/GP and PP share
- goalies: save % and GSAx/shot

Each is smoothed with a LOESS or a quadratic on the age bins.

### Prospects and breakouts (goal 6)

1. **League history table.**
   - Parse the non-NHL `seasonTotals` rows from the cached player landings into `career_seasons`: player, season, league, team, game type, GP, G, A, PTS, and for goalies GAA and SV%.
   - This is a build change in `fhdb`. It is derived only from cached files, with no new fetch.
2. **League equivalency (NHLe).**
   - For each league L, take players with at least 20 GP in L in season s and at least 20 NHL GP in s + 1, aged 25 or under.
   - The factor is the ratio of total NHL points per game to total L points per game. Using totals rather than means of ratios avoids small-denominator blowups.
   - Compute it separately for F and D, with bootstrap CIs.
   - Leagues with fewer than 30 transitions are chained through an intermediate league (for example USHL → NCAA → NHL) where that has more data.
   - Leagues with no reliable path are reported as "no factor".
   - **Cohort** *(my call)*:
     - Main factors use only transitions **into NHL seasons ≥ 2010-11**. Landing pages exist only for players seen in 2010+ games, so earlier transitions are biased toward players who lasted.
     - A sensitivity column also includes earlier transitions.
3. **Breakout test.** *(my calls: outcome stat, tiers, regressor)*
   - For NHL skaters aged 24 or under, take the residual of next-season change (actual delta minus the age-curve delta).
   - **Outcome:** regressed **points per game**, the main outcome because it captures role growth, which is what a fantasy breakout is. Regressed **points/60** is a secondary outcome.
   - Regress the residual on pedigree: peak pre-NHL NHLe points per game at age ≤ 20, log draft overall, and the player's current **regressed** NHL rate. Using the regressed rate keeps regression to the mean out of the pedigree effect.
   - Output the extra expected improvement by tier and age, with uncertainty.
     - Tiers combine draft band (1–10, 11–32, 33–96, later or undrafted) with NHLe-peak tercile.
     - Each cell needs at least 30 player-seasons; smaller cells are merged with the neighbouring tercile.
   - Answers the question: do elite prospects improve faster than the age curve says?

### Rink scorer bias (goal 7)

For each arena and season, compute (home + away events recorded in that arena per 60) divided by (the same two teams' events in their other games). This is done for hits, blocks, giveaways and takeaways.

Factors are shrunk across seasons with the same empirical-Bayes machinery. Step 4 uses them to adjust per-game expectations by venue. The study also reports how stable each rink's factor is from year to year, which tells step 4 whether a rink effect is a real scorer habit.

## Outputs

**DuckDB tables (replaced each run):**

- `stat_reliability`: stat, position, strength, unit, mean, talent_sd, K_mom, K_split, overdispersion, n_player_seasons, flag
- `stat_persistence`: stat, position, strength, rho_yoy, n_pairs
- `ros_validation`: stat, position, cut, method, rmse, mae, n
- `age_curve`: stat, position, age, delta, delta_uncorrected, n
- `career_seasons`: written by `fhdb build` from cached landings
- `league_equivalency`: league, position, factor, lo, hi, n_transitions, via, factor_incl_pre2010
- `prospect_effect`: stat, tier, age, extra_delta, lo, hi, n
- `rink_bias`: home_id, season, stat, factor, factor_shrunk, n_games
- `goalie_findings`: a small table of the wins, shutouts and start-share results

**Report:** `data/study-report.md`, opening with a plain-language summary. For example:

- "Shots per 60 is half signal after ~N games"
- "Shooting % needs ~M shots"
- "PP share is the most stable role stat"
- "Wins are X% team"

This is followed by every table and the validation scoreboard.

**CLI:**

- `fhdb study` writes the tables and the report.
- It refuses, with a one-line error, if fewer than 5 completed seasons exist or `xg_shots` doesn't cover them.
- `fhdb build` additionally writes `career_seasons`.

## Success criteria

1. Every stat in the Units table has K_mom, K_split, ρ and a validation row at every cut, or an explicit flag explaining why not.
2. The shrunk method beats raw and last-season on exposure-weighted RMSE for the large majority of stat × cut cells. Every exception is listed.
3. Age curves and NHLe factors carry uncertainty and sample counts. Leagues or ages with too little data are marked, not hidden.
4. The goalie section quantifies the team-versus-goalie split for wins and shutouts.
5. Re-running after more seasons arrive needs no code change.

## Short seasons *(my call)*

2012-13 (48 games) and 2019-20 / 2020-21 (shortened) can't reach some cut + remaining thresholds. Those cells are skipped, and the skipped (season, cut) pairs are listed in the report.

## Left to the builder

- LOESS versus quadratic smoothing for age curves.
- Bootstrap sizes, as long as they are at least 500.
- How the chained-NHLe path is chosen when several exist.
- Report layout.
