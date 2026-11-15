"""Game, player-game and goalie-game rows."""
from collections import Counter, defaultdict

from fhdb.events import strength_for


def _clock(t: str | None) -> int:
    if not t or ":" not in t:
        return 0
    m, s = t.split(":")
    return int(m) * 60 + int(s)


def game_info(box: dict) -> dict:
    last = box.get("gameOutcome", {}).get("lastPeriodType")
    return {
        "game_id": box["id"],
        "season": box["season"],
        "game_type": box["gameType"],
        "date": box["gameDate"],
        "home_id": box["homeTeam"]["id"],
        "away_id": box["awayTeam"]["id"],
        "home_score": box["homeTeam"].get("score"),
        "away_score": box["awayTeam"].get("score"),
        "went_ot": last in ("OT", "SO"),
        "went_so": last == "SO",
        "venue": (box.get("venue") or {}).get("default"),
    }


def _box_players(box: dict, groups: tuple[str, ...]):
    for side in ("homeTeam", "awayTeam"):
        for grp in groups:
            for p in box["playerByGameStats"][side].get(grp, []):
                yield side, p


def _event_counts(game: dict, events_rows: list[dict]) -> dict[int, Counter]:
    c: dict[int, Counter] = defaultdict(Counter)
    last_sit = None  # strength before a penalty shot: officially an SH/PP goal keeps the strength it was awarded at
    for e in events_rows:
        if e["is_shootout"]:
            continue
        t = e["type"]
        sit = None
        if e["home_skaters"] is not None:
            sit = {"home_skaters": e["home_skaters"], "away_skaters": e["away_skaters"],
                   "home_goalie": int(e["home_goalie_in"]), "away_goalie": int(e["away_goalie_in"])}
            if e["home_skaters"] + e["away_skaters"] == 1:  # penalty shot (1v0)
                sit = last_sit
            else:
                last_sit = sit
        if t == "goal":
            _, pp, sh = strength_for(e["event_team_id"] == game["home_id"], sit) if sit else ("", False, False)
            shot = int(e["shot_type"] is not None)  # awarded goals have no shot type and aren't shots officially
            c[e["scorer_id"]].update(goals=1, sog=shot, attempts=shot, ppg=pp, shg=sh)
            for col, key in (("assist1_id", "a1"), ("assist2_id", "a2")):
                if e[col]:
                    c[e[col]].update({key: 1, "ppa": pp, "sha": sh})
        elif t == "shot-on-goal":
            c[e["shooter_id"]].update(sog=1, attempts=1)
        elif t == "missed-shot":
            c[e["shooter_id"]].update(attempts=1)
        elif t == "blocked-shot":
            c[e["shooter_id"]].update(attempts=1)
            if e["reason"] != "teammate-blocked":
                c[e["blocker_id"]].update(blocks=1)
        elif t == "hit":
            c[e["hitter_id"]].update(hits=1)
        elif t == "faceoff":
            c[e["fo_winner_id"]].update(fow=1)
            c[e["fo_loser_id"]].update(fol=1)
    return c


def _linemates(shared: dict[tuple[int, int], int]) -> dict[int, list[int]]:
    per: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for (a, b), s in shared.items():
        per[a].append((s, b))
        per[b].append((s, a))
    return {pid: [m for _, m in sorted(v, key=lambda x: (-x[0], x[1]))[:2]] for pid, v in per.items()}


def _toi(t: dict | None, official: int) -> dict:
    """Official boxscore TOI; the shift-derived EV/PP/SH split is rescaled to it (NHL shift charts
    occasionally carry extra or overlapping shifts)."""
    if not t or not t["toi"]:
        return {"toi": official, "toi_ev": None, "toi_pp": None, "toi_sh": None}
    pp, sh = round(t["toi_pp"] * official / t["toi"]), round(t["toi_sh"] * official / t["toi"])
    return {"toi": official, "toi_ev": official - pp - sh, "toi_pp": pp, "toi_sh": sh}


def player_games(game: dict, box: dict, events_rows: list[dict], toi: dict[int, dict],
                 shared: dict[tuple[int, int], int]) -> list[dict]:
    counts = _event_counts(game, events_rows)
    mates = _linemates(shared)
    missing = not toi
    rows = []
    for side, p in _box_players(box, ("forwards", "defense")):
        if _clock(p.get("toi")) == 0:  # dressed but never played: not a game played officially
            continue
        pid = p["playerId"]
        is_home = side == "homeTeam"
        c = counts.get(pid, Counter())
        t = toi.get(pid)
        lm = mates.get(pid, [])
        rows.append({
            "game_id": game["game_id"], "season": game["season"], "game_type": game["game_type"], "date": game["date"],
            "player_id": pid,
            "team_id": game["home_id"] if is_home else game["away_id"],
            "opp_id": game["away_id"] if is_home else game["home_id"],
            "is_home": is_home,
            "position": p.get("position"),
            **_toi(t, _clock(p.get("toi"))),
            **{k: int(c[k]) for k in ("goals", "a1", "a2", "ppg", "ppa", "shg", "sha", "sog", "attempts",
                                       "blocks", "hits", "fow", "fol")},
            # official SOG: a goal credited without a shot (e.g. put in by a defender) isn't marked in play-by-play
            "sog": p["sog"] if p.get("sog") is not None else int(c["sog"]),
            "pim": p.get("pim", 0),
            "plus_minus": p.get("plusMinus", 0),
            "linemate1_id": lm[0] if len(lm) > 0 else None,
            "linemate2_id": lm[1] if len(lm) > 1 else None,
            "shifts_missing": missing,
        })
    return rows


def goalie_games(game: dict, box: dict) -> list[dict]:
    rows = []
    for side, p in _box_players(box, ("goalies",)):
        toi = _clock(p.get("toi"))
        if toi == 0:
            continue  # dressed backup who didn't play
        is_home = side == "homeTeam"
        rows.append({
            "game_id": game["game_id"], "season": game["season"], "game_type": game["game_type"], "date": game["date"],
            "player_id": p["playerId"],
            "team_id": game["home_id"] if is_home else game["away_id"],
            "toi": toi,
            "shots_against": p.get("shotsAgainst", 0),
            "saves": p.get("saves", 0),
            "goals_against": p.get("goalsAgainst", 0),
            "decision": p.get("decision"),
        })
    used = Counter(r["team_id"] for r in rows)
    for r in rows:
        r["shutout"] = used[r["team_id"]] == 1 and r["goals_against"] == 0
    return rows
