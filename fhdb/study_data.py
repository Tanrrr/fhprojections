"""Game-level panels (skater, goalie, team) and the registry of stats the stability study measures."""
from dataclasses import dataclass

import pandas as pd

PP_SKATERS = 5  # ponytail: team PP minutes = Σ skaters' PP time / 5; 4v3 time slightly undercounts


@dataclass(frozen=True)
class Stat:
    name: str
    kind: str  # rate | prop | role | diff (diff: split-half K only)
    num: str
    den: str
    level: str  # player | goalie | team
    positions: tuple[str, ...]
    unit: str


FD = ("F", "D")


def _p(name, kind, num, den, unit, positions=FD):
    return Stat(name, kind, num, den, "player", positions, unit)


STATS: tuple[Stat, ...] = (
    _p("goals", "rate", "goals", "toi_min", "minutes"),
    _p("assists", "rate", "assists", "toi_min", "minutes"),
    _p("a1", "rate", "a1", "toi_min", "minutes"),
    _p("a2", "rate", "a2", "toi_min", "minutes"),
    _p("points", "rate", "points", "toi_min", "minutes"),
    _p("primary_points", "rate", "primary_points", "toi_min", "minutes"),
    _p("ev_points", "rate", "ev_points", "toi_ev_min", "minutes"),
    _p("ppp", "rate", "ppp", "toi_pp_min", "minutes"),
    _p("shp", "rate", "shp", "toi_sh_min", "minutes"),
    _p("sog", "rate", "sog", "toi_min", "minutes"),
    _p("ixg", "rate", "ixg", "toi_min", "minutes"),
    _p("hits", "rate", "hits", "toi_min", "minutes"),
    _p("blocks", "rate", "blocks", "toi_min", "minutes"),
    _p("pim", "rate", "pim", "toi_min", "minutes"),
    _p("takeaways", "rate", "takeaways", "toi_min", "minutes"),
    _p("giveaways", "rate", "giveaways", "toi_min", "minutes"),
    _p("fow", "rate", "fow", "toi_min", "minutes", ("F",)),
    _p("sh_pct", "prop", "goals", "sog", "shots"),
    _p("fo_pct", "prop", "fow", "fo", "faceoffs", ("F",)),
    _p("ipp", "prop", "points", "onice_gf", "on-ice goals"),
    _p("onice_sh_pct", "prop", "onice_gf", "onice_sf", "on-ice shots"),
    _p("pp_share", "prop", "toi_pp_min", "team_pp_min", "team PP minutes"),
    _p("toi_pg", "role", "toi_min", "games", "games"),
    _p("toi_ev_pg", "role", "toi_ev_min", "games", "games"),
    _p("toi_pp_pg", "role", "toi_pp_min", "games", "games"),
    _p("toi_sh_pg", "role", "toi_sh_min", "games", "games"),
    _p("points_pg", "role", "points", "games", "games"),
    _p("plus_minus", "diff", "plus_minus", "games", "games"),
    _p("finishing", "diff", "goals_minus_ixg", "sog", "shots"),
    Stat("sv_pct", "prop", "saves", "shots_against", "goalie", ("G",), "shots"),
    Stat("sv_pct_5v5", "prop", "saves_5v5", "sa_5v5", "goalie", ("G",), "shots"),
    Stat("gsax_per_shot", "diff", "gsax", "unblocked_against", "goalie", ("G",), "shots"),
    Stat("wins_ps", "role", "win", "games", "goalie", ("G",), "starts"),
    Stat("shutouts_ps", "role", "shutout", "games", "goalie", ("G",), "starts"),
    Stat("saves_ps", "role", "saves", "games", "goalie", ("G",), "starts"),
    Stat("ga60", "rate", "ga", "toi_min", "goalie", ("G",), "minutes"),
    Stat("xgf60", "rate", "xgf_ev", "ev_min", "team", ("team",), "minutes"),
    Stat("xga60", "rate", "xga_ev", "ev_min", "team", ("team",), "minutes"),
    Stat("pp_min_pg", "role", "pp_min", "games", "team", ("team",), "games"),
    Stat("gf_pg", "role", "gf", "games", "team", ("team",), "games"),
    Stat("ga_pg", "role", "ga", "games", "team", ("team",), "games"),
    Stat("sa60", "rate", "sa", "toi_min", "team", ("team",), "minutes"),
)
STAT_BY_NAME = {s.name: s for s in STATS}
RINK_STATS = ("hits", "blocks", "takeaways", "giveaways")
AGE_STATS = ("goals", "primary_points", "sog", "ixg", "sh_pct", "hits", "blocks", "toi_pg", "pp_share", "points_pg",
             "points", "sv_pct", "gsax_per_shot")
AGE_CORRECTED = tuple(s for s in AGE_STATS if s not in ("hits", "blocks"))

PLAYER_SQL = """
WITH ixg AS (
    SELECT s.game_id, s.shooter_id AS player_id, sum(x.xg_flurry) AS ixg
    FROM xg_shots x JOIN shots s USING (game_id, event_id) GROUP BY ALL
), tg AS (
    SELECT game_id, actor_id AS player_id, sum((type = 'takeaway')::INT) AS takeaways,
           sum((type = 'giveaway')::INT) AS giveaways
    FROM events WHERE type IN ('takeaway', 'giveaway') AND actor_id IS NOT NULL GROUP BY ALL
), onice AS (
    SELECT o.game_id, o.player_id, sum((e.type = 'goal')::INT) AS gf, count(*) AS sf
    FROM event_on_ice o JOIN events e USING (game_id, event_id)
    WHERE NOT o.is_goalie AND e.event_team_id = o.team_id AND e.type IN ('goal', 'shot-on-goal') AND NOT e.is_shootout
    GROUP BY ALL
), teampp AS (
    SELECT game_id, team_id, sum(toi_pp) / {k} / 60.0 AS team_pp_min FROM player_games GROUP BY ALL
)
SELECT pg.game_id, pg.season, pg.date, pg.player_id, pg.team_id, pg.opp_id, g.home_id AS venue_id,
       CASE WHEN pg.position = 'D' THEN 'D' ELSE 'F' END AS position_group,
       pg.toi / 60.0 AS toi_min, pg.toi_ev / 60.0 AS toi_ev_min, pg.toi_pp / 60.0 AS toi_pp_min,
       pg.toi_sh / 60.0 AS toi_sh_min,
       pg.goals, pg.a1, pg.a2, pg.a1 + pg.a2 AS assists, pg.goals + pg.a1 + pg.a2 AS points,
       pg.goals + pg.a1 AS primary_points,
       pg.goals + pg.a1 + pg.a2 - pg.ppg - pg.ppa - pg.shg - pg.sha AS ev_points,
       pg.ppg + pg.ppa AS ppp, pg.shg + pg.sha AS shp, pg.ppg, pg.shg, pg.sog,
       coalesce(ixg.ixg, 0) AS ixg, pg.goals - coalesce(ixg.ixg, 0) AS goals_minus_ixg,
       pg.hits, pg.blocks, pg.pim, coalesce(tg.takeaways, 0) AS takeaways, coalesce(tg.giveaways, 0) AS giveaways,
       pg.fow, pg.fol, pg.fow + pg.fol AS fo, pg.plus_minus,
       coalesce(onice.gf, 0) AS onice_gf, coalesce(onice.sf, 0) AS onice_sf, teampp.team_pp_min, 1 AS games
FROM player_games pg
JOIN games g USING (game_id)
LEFT JOIN ixg USING (game_id, player_id)
LEFT JOIN tg USING (game_id, player_id)
LEFT JOIN onice USING (game_id, player_id)
LEFT JOIN teampp ON teampp.game_id = pg.game_id AND teampp.team_id = pg.team_id
WHERE pg.game_type = 2
ORDER BY pg.date, pg.game_id, pg.player_id
"""

GOALIE_SQL = """
WITH gg AS (
    SELECT *, row_number() OVER (PARTITION BY game_id, team_id ORDER BY toi DESC, player_id) = 1 AS started
    FROM goalie_games WHERE game_type = 2 AND toi > 0
), faced AS (
    SELECT s.game_id, s.goalie_id AS player_id, sum(x.xg_cal) AS xga, count(*) AS unblocked_against,
           sum((s.strength = '5v5' AND s.type IN ('goal', 'shot-on-goal'))::INT) AS sa_5v5,
           sum((s.strength = '5v5' AND s.type = 'shot-on-goal')::INT) AS saves_5v5
    FROM shots s JOIN xg_shots x USING (game_id, event_id)
    WHERE s.goalie_id IS NOT NULL AND NOT coalesce(s.empty_net, false)
    GROUP BY ALL
)
SELECT gg.game_id, gg.season, gg.date, gg.player_id, gg.team_id, g.home_id AS venue_id, gg.started,
       gg.toi / 60.0 AS toi_min, gg.shots_against, gg.saves, gg.goals_against AS ga,
       coalesce(f.saves_5v5, 0) AS saves_5v5, coalesce(f.sa_5v5, 0) AS sa_5v5, coalesce(f.xga, 0) AS xga,
       coalesce(f.unblocked_against, 0) AS unblocked_against, coalesce(f.xga, 0) - gg.goals_against AS gsax,
       (gg.decision = 'W')::INT AS win, (gg.decision = 'L')::INT AS loss, (gg.decision = 'O')::INT AS otl,
       gg.shutout::INT AS shutout, 1 AS games
FROM gg JOIN games g USING (game_id) LEFT JOIN faced f USING (game_id, player_id)
ORDER BY gg.date, gg.game_id, gg.player_id
"""

TEAM_SQL = """
WITH t AS (
    SELECT game_id, team_id, any_value(opp_id) AS opp_id, sum(toi_ev) / {k} / 60.0 AS ev_min,
           sum(toi_pp) / {k} / 60.0 AS pp_min, sum(sog) AS sog
    FROM player_games WHERE game_type = 2 GROUP BY ALL
), xg AS (
    SELECT s.game_id, s.shooter_team_id AS team_id, sum(x.xg_cal) AS xg
    FROM shots s JOIN xg_shots x USING (game_id, event_id)
    WHERE s.strength IN ('5v5', '4v4', '3v3') GROUP BY ALL
), len AS (
    SELECT game_id, greatest(60.0, max(game_seconds) / 60.0) AS toi_min FROM events WHERE NOT is_shootout GROUP BY 1
)
SELECT t.game_id, g.season, g.date, t.team_id, t.opp_id, g.home_id AS venue_id, t.ev_min,
       coalesce(xf.xg, 0) AS xgf_ev, coalesce(xa.xg, 0) AS xga_ev, t.pp_min,
       CASE WHEN t.team_id = g.home_id THEN g.home_score ELSE g.away_score END AS gf,
       CASE WHEN t.team_id = g.home_id THEN g.away_score ELSE g.home_score END AS ga,
       o.sog AS sa, len.toi_min, 1 AS games
FROM t JOIN games g USING (game_id)
JOIN t o ON o.game_id = t.game_id AND o.team_id = t.opp_id
LEFT JOIN xg xf ON xf.game_id = t.game_id AND xf.team_id = t.team_id
LEFT JOIN xg xa ON xa.game_id = t.game_id AND xa.team_id = t.opp_id
LEFT JOIN len ON len.game_id = t.game_id
ORDER BY g.date, t.game_id, t.team_id
"""


def player_game_panel(con) -> pd.DataFrame:
    return con.execute(PLAYER_SQL.format(k=PP_SKATERS)).df()


def goalie_game_panel(con) -> pd.DataFrame:
    return con.execute(GOALIE_SQL).df()


def team_game_panel(con) -> pd.DataFrame:
    return con.execute(TEAM_SQL.format(k=PP_SKATERS)).df()
