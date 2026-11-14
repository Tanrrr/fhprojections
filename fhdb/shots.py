"""Events -> shot-attempt rows with geometry and pre-shot context (raw xG inputs, no engineered features)."""
import math

from fhdb.events import SHOT_TYPES, strength_for

NET_X = 89.0


def _flip(x, y, same: bool):
    if x is None:
        return None, None
    return (x, y) if same else (-x, -y)


def build_shots(events_rows: list[dict], roster: dict[int, int], players: dict[int, dict], home_id: int) -> list[dict]:
    rows = []
    prev = None
    for e in sorted(events_rows, key=lambda r: r["sort_order"]):
        if e["is_shootout"]:
            continue
        if prev is not None and prev["period"] != e["period"]:
            prev = None
        if e["type"] in SHOT_TYPES and e["shooter_id"] in roster:
            rows.append(_shot_row(e, prev, roster, players, home_id))
        prev = e
    return rows


def _shot_row(e: dict, prev: dict | None, roster: dict[int, int], players: dict[int, dict], home_id: int) -> dict:
    team = roster[e["shooter_id"]]
    is_home = team == home_id
    x, y = _flip(e["x"], e["y"], e["event_team_id"] == team)
    hand = (players.get(e["shooter_id"]) or {}).get("shoots")
    sit = None
    if e["home_skaters"] is not None:
        sit = {"home_skaters": e["home_skaters"], "away_skaters": e["away_skaters"],
               "home_goalie": int(e["home_goalie_in"]), "away_goalie": int(e["away_goalie_in"])}
    label, pp, sh = strength_for(is_home, sit) if sit else (None, None, None)
    opp_goalie_in = e["away_goalie_in"] if is_home else e["home_goalie_in"]
    own, opp = (e["home_score_before"], e["away_score_before"]) if is_home else (e["away_score_before"], e["home_score_before"])
    px = py = pdt = pdist = None
    if prev is not None:
        px, py = _flip(prev["x"], prev["y"], prev["event_team_id"] == team)
        pdt = e["game_seconds"] - prev["game_seconds"]
        if px is not None and x is not None:
            pdist = math.hypot(x - px, y - py)
    return {
        "game_id": e["game_id"], "event_id": e["event_id"], "season": e.get("season"), "game_type": e.get("game_type"),
        "period": e["period"], "game_seconds": e["game_seconds"], "type": e["type"], "is_goal": e["type"] == "goal",
        "shooter_id": e["shooter_id"], "shooter_team_id": team, "goalie_id": e.get("goalie_id"),
        "shot_type": e.get("shot_type"), "miss_reason": e.get("reason"), "shooter_hand": hand,
        "x": x, "y": y, "is_block_location": e["type"] == "blocked-shot",
        "distance": None if x is None else math.hypot(NET_X - x, y),
        "angle": None if x is None else abs(math.degrees(math.atan2(y, NET_X - x))),
        "off_wing": None if (x is None or hand is None) else (hand == "L" and y < 0) or (hand == "R" and y > 0),
        "strength": label, "is_pp": pp, "is_sh": sh,
        "empty_net": None if opp_goalie_in is None else not opp_goalie_in,
        "score_diff": own - opp,
        "prev_type": prev and prev["type"],
        "prev_same_team": None if prev is None or prev["event_team_id"] is None else prev["event_team_id"] == team,
        "prev_x": px, "prev_y": py, "prev_dt": pdt, "prev_dist": pdist,
    }
