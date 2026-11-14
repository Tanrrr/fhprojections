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
