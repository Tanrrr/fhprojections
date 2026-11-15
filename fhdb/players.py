"""Player landing pages -> players rows and official NHL season totals."""
from collections import defaultdict

STAT_KEYS = {"gp": "gamesPlayed", "goals": "goals", "assists": "assists", "shots": "shots",
             "ppg": "powerPlayGoals", "ppp": "powerPlayPoints", "shg": "shorthandedGoals"}


def _name(v) -> str | None:
    return v.get("default") if isinstance(v, dict) else v


def parse_player(landing: dict) -> dict:
    draft = landing.get("draftDetails") or {}
    return {
        "player_id": landing["playerId"],
        "first_name": _name(landing.get("firstName")),
        "last_name": _name(landing.get("lastName")),
        "birth_date": landing.get("birthDate"),
        "position": landing.get("position"),
        "shoots": landing.get("shootsCatches"),
        "height_in": landing.get("heightInInches"),
        "weight_lb": landing.get("weightInPounds"),
        "draft_year": draft.get("year"),
        "draft_round": draft.get("round"),
        "draft_overall": draft.get("overallPick"),
    }


def _toi_s(avg: str | None) -> int | None:
    if not avg or ":" not in avg:
        return None
    m, s = avg.split(":")
    return int(m) * 60 + int(s)


def official_season_totals(landing: dict) -> list[dict]:
    """NHL rows summed over teams (traded players have one row per team)."""
    acc: dict[tuple[int, int], dict] = defaultdict(lambda: {k: 0 for k in STAT_KEYS} | {"toi_s": 0})
    for s in landing.get("seasonTotals", []):
        if s.get("leagueAbbrev") != "NHL" or s.get("gameTypeId") not in (2, 3):
            continue
        a = acc[(s["season"], s["gameTypeId"])]
        for k, src in STAT_KEYS.items():
            a[k] += s.get(src) or 0
        avg = _toi_s(s.get("avgToi"))
        a["toi_s"] = None if avg is None or a["toi_s"] is None else a["toi_s"] + avg * (s.get("gamesPlayed") or 0)
    return [{"player_id": landing["playerId"], "season": season, "game_type": gt, **v}
            for (season, gt), v in acc.items()]


def career_rows(landing: dict) -> list[dict]:
    """Every league's regular-season row (junior, minor, Europe, international, NHL) for prospect/NHLe work."""
    out = []
    for s in landing.get("seasonTotals", []):
        if s.get("gameTypeId") != 2:
            continue
        out.append({"player_id": landing["playerId"], "season": s.get("season"), "league": s.get("leagueAbbrev"),
                    "team": (s.get("teamName") or {}).get("default"), "gp": s.get("gamesPlayed"),
                    "goals": s.get("goals"), "assists": s.get("assists"), "points": s.get("points"),
                    "gaa": s.get("goalsAgainstAvg"), "sv_pct": s.get("savePctg")})
    return out
