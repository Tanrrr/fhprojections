"""Shift charts -> shift rows, on-ice players per event, EV/PP/SH TOI and shared 5v5 time."""
from collections import defaultdict

SHIFT_TYPE_CODE = 517
PERIOD_S = 1200


def _clock(t: str | None) -> int | None:
    if not t or ":" not in t:
        return None
    m, s = t.split(":")
    return int(m) * 60 + int(s)


def parse_shifts(shifts_json: dict | None) -> list[dict]:
    rows, seen = [], set()
    for d in (shifts_json or {}).get("data") or []:
        if d.get("typeCode") != SHIFT_TYPE_CODE:
            continue
        start, end = _clock(d.get("startTime")), _clock(d.get("endTime"))
        if start is None or end is None or end <= start:
            continue
        base = (d["period"] - 1) * PERIOD_S
        key = (d["playerId"], base + start, base + end)
        if key in seen:
            continue
        seen.add(key)
        rows.append({"game_id": d["gameId"], "player_id": d["playerId"], "team_id": d["teamId"],
                     "period": d["period"], "start_s": base + start, "end_s": base + end})
    return rows


def _grid(shift_rows: list[dict], closed_end: bool) -> dict[int, set[int]]:
    """second -> player ids. closed_end=False: [start, end); True: (start, end]."""
    g: dict[int, set[int]] = defaultdict(set)
    off = 1 if closed_end else 0
    for s in shift_rows:
        for t in range(s["start_s"] + off, s["end_s"] + off):
            g[t].add(s["player_id"])
    return g


def on_ice(shift_rows: list[dict], events_rows: list[dict], goalie_ids: set[int]) -> list[dict]:
    if not shift_rows:
        return []
    team = {s["player_id"]: s["team_id"] for s in shift_rows}
    open_g, closed_g = _grid(shift_rows, False), _grid(shift_rows, True)
    out = []
    for e in events_rows:
        if e["is_shootout"]:
            continue
        grid = open_g if e["type"] == "faceoff" else closed_g
        for pid in grid.get(e["game_seconds"], ()):
            out.append({"game_id": e["game_id"], "event_id": e["event_id"], "player_id": pid,
                        "team_id": team[pid], "is_goalie": pid in goalie_ids})
    return out


def _seconds(shift_rows: list[dict], goalie_ids: set[int]):
    """Yields (second, {team: (skater_ids, goalie_on)})."""
    team = {s["player_id"]: s["team_id"] for s in shift_rows}
    teams = set(team.values())
    for t, pids in sorted(_grid(shift_rows, False).items()):
        state = {tm: ([], False) for tm in teams}
        for pid in pids:
            sk, g = state[team[pid]]
            if pid in goalie_ids:
                state[team[pid]] = (sk, True)
            else:
                sk.append(pid)
        yield t, state


def toi_split(shift_rows: list[dict], goalie_ids: set[int]) -> dict[int, dict]:
    # ponytail: strength from per-second on-ice counts; line-change overlaps can mislabel a few
    # seconds as PP/SH. Upgrade path: require the count to persist >= N seconds if PP TOI looks noisy.
    if not shift_rows:
        return {}
    out: dict[int, dict] = defaultdict(lambda: {"toi": 0, "toi_ev": 0, "toi_pp": 0, "toi_sh": 0})
    for _, state in _seconds(shift_rows, goalie_ids):
        eff = {tm: len(sk) - (0 if g else 1) for tm, (sk, g) in state.items()}
        for tm, (sk, g) in state.items():
            opp = max((v for k, v in eff.items() if k != tm), default=eff[tm])
            key = "toi_pp" if eff[tm] > opp else "toi_sh" if eff[tm] < opp else "toi_ev"
            for pid in sk:
                out[pid]["toi"] += 1
                out[pid][key] += 1
    for s in shift_rows:  # goalies: total TOI only
        if s["player_id"] in goalie_ids:
            d = out[s["player_id"]]
            d["toi"] += s["end_s"] - s["start_s"]
            d["toi_ev"] += s["end_s"] - s["start_s"]
    return dict(out)


def shared_5v5_seconds(shift_rows: list[dict], goalie_ids: set[int]) -> dict[tuple[int, int], int]:
    """(player_a, player_b) with a < b, same team -> seconds together at 5v5 with both goalies in."""
    shared: dict[tuple[int, int], int] = defaultdict(int)
    for _, state in _seconds(shift_rows, goalie_ids):
        if len(state) != 2 or not all(len(sk) == 5 and g for sk, g in state.values()):
            continue
        for sk, _ in state.values():
            ids = sorted(sk)
            for i, a in enumerate(ids):
                for b in ids[i + 1:]:
                    shared[(a, b)] += 1
    return dict(shared)


GOALIE_ON_MIN_SHARE = 0.90  # pulled-goalie time is a few minutes at most
SKATERS_MIN_SHARE = 0.95


def shifts_usable(shift_rows: list[dict], goalie_ids: set[int]) -> bool:
    """False when the chart is missing a team, a goalie or many skaters: strength-based TOI would be wrong."""
    if len({s["team_id"] for s in shift_rows}) != 2:
        return False
    total, goalie_on, enough = 0, {}, {}
    teams = {s["team_id"] for s in shift_rows}
    for _, state in _seconds(shift_rows, goalie_ids):
        total += 1
        for tm in teams:
            sk, g = state.get(tm, ([], False))
            goalie_on[tm] = goalie_on.get(tm, 0) + g
            enough[tm] = enough.get(tm, 0) + (len(sk) >= 3)
    return total > 0 and all(goalie_on[t] >= GOALIE_ON_MIN_SHARE * total and enough[t] >= SKATERS_MIN_SHARE * total
                             for t in teams)
