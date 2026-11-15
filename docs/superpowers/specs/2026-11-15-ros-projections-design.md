# Rest-of-season projections: design

Status: Draft 2026-11-15 (builder check done)
Step 4 of 4 (database → xG model → stability study → **ROS projections**). Built on `fhdb` (step 1), the xG tables (step 2) and the study tables (step 3).

## Why

The user wants their own rest-of-season (ROS) fantasy projections for **waiver and trade decisions**, under **their league's points scoring**. Each player gets a **range of outcomes**, not a single number, so a high-variance young player and a steady veteran with the same average look different.

The inputs are what the user named at the start:
- role, TOI and PP
- team xGF
- individual xG
- shots and blocks
- age curves, with breakouts for young elite prospects and regression for older players

Steps 1–3 exist so that each of those is measured and trusted to the right degree.

## Goals

1. For every active skater and goalie, simulate the rest of the season many times. Report:
   - per fantasy category: mean, 10th, 50th and 90th percentile
   - fantasy points under the user's scoring: 10th, 25th, 50th, 75th and 90th percentile
   - expected games played
2. **Any standard points-league scoring**, set in a small file. Scoring is applied *after* simulation, so changing it doesn't need a re-simulation (simulated category totals are kept per run).
3. **Honest ranges.** A backtest on past seasons shows the 10–90 range holds about 80% of actual outcomes.
4. **Manual overrides** for what public data can't know: injured until a date, a forced role (e.g. PP1), or excluded.
5. **Refreshes daily** after `fhdb fetch --since-last && fhdb build --season <current>`.

## Non-goals

- Weekly start/sit and draft rankings. These are later uses of the same engine, kept possible because `--as-of` and `end_date` define any window. No per-game simulation table is stored. *(My call.)*
- An interactive page. The output is a CSV and a markdown table; a page can come later.
- Live injury news, line combinations from news sources, or any paid or scraped data (public data only, per step 1).
- Categories leagues rarely score that our data can't support well: GWG, TOI-as-a-category, and faceoff % as a points category. FOW and FOL are supported.

## Anti-goals

- **Overconfident ranges.** If the 10–90 band holds far fewer than 80% of real outcomes in the backtest, the model has failed, even if its medians look good.
- **Leaking the future into the backtest.** A projection "as of date X" uses only games before X, and constants fitted without that season (the step 3 leave-one-season-out discipline).
- **Silently ignoring step 3's flags.** Stats flagged "no talent signal", and shp (whose constants step 3 found unreliable), fall back to league or position means with a note, not a fake precision.

## Constraints

- **Data:** everything comes from the database. Two small additions to the daily fetch, both public NHL API: the schedule, and current team rosters (32 requests). *(My call: rosters are needed so injured stars and call-ups who haven't played yet this season still get projected.)*
- **Dependencies:** numpy, pandas and scipy only. No new dependencies.
- **Runtime:** a full run (about 900 players, rest of season, 2,000 simulations) under about 3 minutes.
- **Conventions:**
  - commands under the `fhdb` CLI
  - tables replaced on each run
  - tests only for important flows

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | Formula-based: shrunk rate × projected games → mean and variance, bell-curve range | Instant, but links between categories (shared ice time, team scoring) must be hand-coded, and rare events (shutouts, SHP) aren't bell-shaped |
| **B (chosen)** | **Monte Carlo season simulation** | Links come for free, ranges are honest, and one simulation serves any scoring. More code; seconds-to-minutes runtime. |
| C | ML model predicting ROS fantasy points | Learns from history but discards step 3's constants, needs retraining per scoring, and can't explain itself |

User chose B.

## The schedule

`fetch` already pulls the season's game list, and that list includes future games with date, home and away. Cache it as `{season}/schedule` (versioned like every other file). `build` writes a `schedule` table: `game_id, season, game_type, date, home_id, away_id, final`.

Back-to-backs (a team playing on consecutive days) are derived from dates.

## The simulation

### Talent (drawn once per simulated season per player)

For each simulated stat, the player's true per-60 or per-trial rate is drawn from its posterior. That is the step 3 shrink:

- **Prior:**
  - mean = league/position mean + ρ·(last-season regressed value − mean) + age-curve delta
  - variance = σ²(1 − ρ²·rel_prev)
- **Breakout adjustment.** For skaters aged ≤ 24, the prior mean of their scoring rates gets the `prospect_model` extra improvement, from their NHLe peak, draft position and current value. Converted from points/GP to rate terms *(my call: proportional to each scoring rate)*.
- **Update:** with this season's games to date → posterior mean `(N + K_eff·prior_mean) / (D + K_eff)`, and posterior variance `npu / (D + K_eff)`.
- **Distribution:** draw from a Gamma (rates) or Beta (proportions) with that mean and variance. Talent is drawn **once per simulated season** and held for every game, so a run where he's truly better stays better all year. This is the main source of honest range width.

**Simulated skater rates** *(my call: built only from stats step 3 already has constants for)*:

- **Points by strength:**
  - EV points per EV minute (`ev_points`)
  - PP points per PP minute (`ppp`)
  - SH points per SH minute (`shp`, flagged unreliable, so the position mean is used)
- **Goals within those points** are a per-player **goal share** (goals / points). It is fitted in step 4 with the same `reliability` estimator, as a proportion, from the panel.
  - **Individual xG enters here:** the prior mean of the goal share is the player's shrunk ixG/60 × finishing (`shooter_skill` pooled GAx per shot, applied to his shots), divided by his shrunk points/60, capped to [0.1, 0.9].
  - A finisher with high ixG is projected to score more of his points as goals.
- **Assists** = points − goals. Both are split by strength the same way, giving PPG/PPA and SHG/SHA.
- **All situations:** shots/60, hits/60, blocks/60, PIM/60, FOW/60, FOL/60, takeaways/60, giveaways/60.
- **Team xGF enters through the environment:** EV and PP point rates are scaled by (current team's shrunk xGF/60 ÷ the team environment the player's history came from). A traded player moving to a stronger team projects up.

**Goalies:** save % talent (Beta).

### Role (per simulated season, with mid-season changes)

- **Expected TOI per game** (EV, PP, SH) comes from the player's shrunk role stats.
- **PP share:**
  - starts at its posterior
  - gets **one chance per simulated season of a role change**, at a random game, with size drawn from the empirical distribution in `pp_share_moves`
  - the probability of a change is the study's observed rate of moves > 0.20, by cut
- **Goalie start share:**
  - posterior start share
  - on the second night of a back-to-back, the starter's probability is reduced to the league's historical rate (computed from data)
  - the "starter loses the job" probability from `goalie_findings` gives one chance per season of a share swap

### Who is projected *(my call)*

Everyone on a current NHL roster, plus anyone who played this season.

- **Players with no NHL history get a prior from their pre-NHL record:**
  - points/GP × the NHLe factor (`league_equivalency`), converted to rates by position
  - other rates at the position mean
- **Players with no usable record at all** get position means and the widest talent variance.

### Availability (games played)

- **Per game,** a player is available unless he's in an injury or absence spell.
- **Spell start probability** per game is estimated from each player's history: games missed while his team played, over the last 3 seasons, shrunk toward the position mean.
- **Spell length** is drawn from the empirical distribution of consecutive games missed across the league.
- **Spells are clumpy,** so a run can lose a month. That is what real injury risk looks like and widens the range realistically.
- **Overrides** (`out_until`) set the player unavailable deterministically before applying the model.

### Each remaining game

For each available game, compute the player's TOI by strength, then expected counts:

```
rate × minutes × opponent factor × team-environment draw × rink factor (hits/blocks/TK/GV at that venue)
```

- **Opponent factor:** the opponent's shrunk xGA/60 (scoring stats) or SA/60 relative to league.
- **Team environment:** a per-game multiplicative draw shared by teammates (mean 1, spread estimated from team game-to-game GF variance). This makes linemates' points correlate.
- **Counts** are Poisson. *(my call: summing per-game expected counts and drawing once per simulated season is equivalent and faster; use whichever vectorizes best.)*
- **+/−:** EV on-ice goals for minus against, from the team's EV GF and GA rates × the player's EV minutes share. Step 3 found +/− barely stable, so player skill isn't modelled.

**Goalie starts:**
- shots against ~ Poisson(team SA/60 adjusted for opponent)
- saves ~ Binomial(shots, save-% talent)
- the team's goals ~ Poisson from the team's GF environment
- win if team goals > GA
- ties go to OT/SO: 50/50 *(my call)*, with the loser credited an OTL
- shutout if GA = 0

Wins are therefore team-driven, consistent with step 3's 71% team finding.

### Output per run

Category totals per player per simulated season, kept in memory. Scoring is applied to give fantasy points per simulated season, and percentiles are taken over simulations.

**Season-to-date stats are added** so the user sees both ROS and full-season totals.

## Season end *(my call: a setting, not a question)*

"Rest of season" ends at `end_date` in the scoring file. By default this is the last NHL regular-season date. Set it to the fantasy playoffs' final day if the league ends earlier. Only schedule games on or before it are simulated.

## Scoring file

`scoring.toml` (an example is committed; the user edits their copy):

```toml
[skater]
G = 3
A = 2
PPP = 1
SHP = 1
SOG = 0.4
HIT = 0.2
BLK = 0.5
PIM = 0
FOW = 0
FOL = 0
PLUSMINUS = 0

end_date = "2027-04-11"   # optional; default = last regular-season game

[goalie]
W = 4
L = 0
OTL = 1
SV = 0.2
GA = -1
SO = 3
```

- **Supported categories:**
  - skaters: G, A, PTS, PPG, PPA, PPP, SHG, SHA, SHP, SOG, HIT, BLK, PIM, FOW, FOL, PLUSMINUS, TK, GV
  - goalies: W, L, OTL, SV, SA, GA, SO
- **Unknown keys** are an error with the list of valid names.
- **Position filters** use NHL positions (C/LW/RW/D/G). *(Fantasy-platform eligibility isn't in public data; a user can add a position override in the overrides file.)*

## Overrides file

`overrides.toml`, optional:

```toml
[[player]]
id = 8478402
out_until = "2026-12-01"

[[player]]
id = 8481528
pp_share = 0.6   # forced PP1 role

[[player]]
id = 8475000
exclude = true
```

Players can also be found by name. The command lists name matches and refuses ambiguous ones.

## Backtest (validation)

`fhdb project-backtest`:
- For each completed season S in the database and as-of dates around games 20 and 41 of the season, project ROS using only games before that date, with step 3 constants fitted without S.
- Compare against what actually happened, under the user's scoring.

**Seasons:**
- Every completed season with a prior season in the database, after the 2010+ backfill finishes (about 13 test seasons).
- The 3-season injury history uses what's available, shrinking harder when it's short.

**If calibration misses** the 75–85% band, one talent-variance multiplier per position group (F, D, G) may be fitted by nested leave-one-season-out on the backtest. Report calibration before and after. The multiplier is applied to current projections and shown in the run metadata. *(My call: one honest, visible knob, not silent tuning.)*

Report:
- **Calibration:** the share of players whose actual ROS fantasy points fall below p10 (target ~10%) and above p90 (target ~10%), by position.
- **Accuracy:** MAE of the median against two baselines:
  - (a) season-to-date points per game × remaining games
  - (b) last season's points per game × remaining games
- **Ranking:** Spearman correlation of median vs actual among the top 300 skaters and the top 60 goalies.
- **Categories:** per category, the same calibration check, so the user can see where the model is over- or under-confident.

## Outputs

- **`fhdb project [--scoring scoring.toml] [--overrides overrides.toml] [--sims 2000] [--as-of DATE]`**
- **DuckDB tables:**
  - `projections`: player, name, team, position, games_remaining, exp_games, per-category mean/p10/p50/p90, fp_p10/p25/p50/p75/p90, fp_to_date, as_of, scoring_hash
  - `projection_runs`: run metadata
- **`data/projections.csv`:** all players, sortable in a spreadsheet.
- **`data/projections.md`:** top 300 skaters and top 60 goalies by median FP, with range columns and a "range width" column. Width is the risk/upside signal for trades.
- **`fhdb project-backtest`** writes `data/projection-backtest.md` and a `projection_backtest` table.

## Success criteria

1. The 10–90 band holds 75–85% of actual ROS outcomes for skaters and goalies in the backtest.
2. Median MAE beats both baselines at both as-of points.
3. Changing the scoring file changes the rankings without re-simulating. Runs with the same seed and inputs give identical output.
4. A full current-season run finishes in about 3 minutes or less.
5. Overrides visibly change the affected players (e.g. `out_until` cuts expected games).

## Left to the builder

- Vectorization strategy and how simulation draws are stored in memory.
- The exact estimator for team-environment spread and injury-spell rates, within the rules above.
- Report formatting.
- Name-matching tolerance for overrides.
