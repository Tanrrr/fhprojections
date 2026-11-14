"""Play-by-play JSON -> event rows with normalized coordinates, game time, strength and score state."""
from statistics import median

SHOT_TYPES = ("goal", "shot-on-goal", "missed-shot", "blocked-shot")
PERIOD_S = 1200

# events.<column> <- details.<key>
PLAYER_COLS = {
    "shooter_id": "shootingPlayerId",
    "scorer_id": "scoringPlayerId",
    "assist1_id": "assist1PlayerId",
    "assist2_id": "assist2PlayerId",
    "goalie_id": "goalieInNetId",
    "blocker_id": "blockingPlayerId",
    "hitter_id": "hittingPlayerId",
    "hittee_id": "hitteePlayerId",
    "fo_winner_id": "winningPlayerId",
    "fo_loser_id": "losingPlayerId",
    "committed_by_id": "committedByPlayerId",
    "drawn_by_id": "drawnByPlayerId",
}


def parse_situation(code: str | None) -> dict | None:
    if not code or len(code) != 4 or not code.isdigit():
        return None
    return {
        "away_goalie": int(code[0]),
        "away_skaters": int(code[1]),
        "home_skaters": int(code[2]),
        "home_goalie": int(code[3]),
    }


def strength_for(team_is_home: bool, sit: dict) -> tuple[str, bool, bool]:
    """(label, is_pp, is_sh) from one team's view. Effective skaters discount a pulled goalie's extra attacker."""
    own, opp = ("home", "away") if team_is_home else ("away", "home")
    own_sk, opp_sk = sit[f"{own}_skaters"], sit[f"{opp}_skaters"]
    own_eff = own_sk - (1 - sit[f"{own}_goalie"])
    opp_eff = opp_sk - (1 - sit[f"{opp}_goalie"])
    return f"{own_sk}v{opp_sk}", own_eff > opp_eff, own_eff < opp_eff


def _clock(t: str) -> int:
    m, s = t.split(":")
    return int(m) * 60 + int(s)


def _attack_sign(plays: list[dict], home_id: int) -> dict[tuple[int, int], int]:
    """(period, team_id) -> +1 if that team attacks +x, -1 if -x. Inferred from median shot x."""
    xs: dict[tuple[int, int], list[int]] = {}
    teams: set[int] = set()
    for p in plays:
        d = p.get("details", {})
        team = d.get("eventOwnerTeamId")
        if team is not None:
            teams.add(team)
        if p["typeDescKey"] in SHOT_TYPES and team is not None and d.get("xCoord") is not None:
            xs.setdefault((p["periodDescriptor"]["number"], team), []).append(d["xCoord"])
    signs = {k: (1 if median(v) > 0 else -1) for k, v in xs.items() if median(v) != 0}
    # Fill a team with no shots in a period from its opponent's direction.
    for (period, team), sign in list(signs.items()):
        for other in teams - {team}:
            signs.setdefault((period, other), -sign)
    return signs


def parse_events(pbp: dict) -> list[dict]:
    game_id, home_id = pbp["id"], pbp["homeTeam"]["id"]
    plays = sorted(pbp["plays"], key=lambda p: p["sortOrder"])
    inferred = _attack_sign(plays, home_id)
    home_score = away_score = 0
    rows = []
    for p in plays:
        d = p.get("details", {})
        pd = p["periodDescriptor"]
        period, team = pd["number"], d.get("eventOwnerTeamId")
        is_so = pd.get("periodType") == "SO"
        sit = parse_situation(p.get("situationCode"))
        x_raw, y_raw = d.get("xCoord"), d.get("yCoord")
        x = y = None
        if x_raw is not None and team is not None:
            side = p.get("homeTeamDefendingSide")
            if side in ("left", "right"):
                home_sign = 1 if side == "left" else -1
                sign = home_sign if team == home_id else -home_sign
            else:
                sign = inferred.get((period, team))
            if sign is not None:
                x, y = x_raw * sign, y_raw * sign
        row = {
            "game_id": game_id,
            "event_id": p["eventId"],
            "sort_order": p["sortOrder"],
            "period": period,
            "period_type": pd.get("periodType"),
            "is_shootout": is_so,
            "game_seconds": (period - 1) * PERIOD_S + _clock(p["timeInPeriod"]),
            "type": p["typeDescKey"],
            "event_team_id": team,
            "x": x,
            "y": y,
            "x_raw": x_raw,
            "y_raw": y_raw,
            "zone": d.get("zoneCode"),
            "home_skaters": sit and sit["home_skaters"],
            "away_skaters": sit and sit["away_skaters"],
            "home_goalie_in": sit and bool(sit["home_goalie"]),
            "away_goalie_in": sit and bool(sit["away_goalie"]),
            "home_score_before": home_score,
            "away_score_before": away_score,
            "shot_type": d.get("shotType"),
            "penalty_minutes": d.get("duration"),
            "reason": d.get("reason"),
            **{col: d.get(key) for col, key in PLAYER_COLS.items()},
        }
        if row["type"] == "goal" and row["shooter_id"] is None:
            row["shooter_id"] = row["scorer_id"]
        rows.append(row)
        if row["type"] == "goal" and not is_so:
            if team == home_id:
                home_score += 1
            else:
                away_score += 1
    return rows
