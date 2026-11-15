"""League scoring and manual overrides for projections (TOML files the user edits)."""
import hashlib
import json
import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

SKATER_CATS = ("G", "A", "PTS", "PPG", "PPA", "PPP", "SHG", "SHA", "SHP", "SOG", "HIT", "BLK", "PIM", "FOW", "FOL",
               "PLUSMINUS", "TK", "GV")
GOALIE_CATS = ("W", "L", "OTL", "SV", "SA", "GA", "SO")


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Scoring:
    skater: dict
    goalie: dict
    end_date: date | None
    digest: str


@dataclass(frozen=True)
class Override:
    player_id: int
    out_until: date | None
    pp_share: float | None
    exclude: bool


def _weights(section: dict, valid: tuple[str, ...], label: str) -> dict:
    unknown = sorted(set(section) - set(valid))
    if unknown:
        raise ConfigError(f"unknown {label} categories: {unknown}; valid: {list(valid)}")
    return {c: float(section.get(c, 0)) for c in valid}


def _date(v) -> date | None:
    if v is None:
        return None
    return v if isinstance(v, date) else date.fromisoformat(str(v))


def load_scoring(path: Path) -> Scoring:
    try:
        cfg = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"scoring file {path}: {e}") from e
    sk = _weights(cfg.get("skater", {}), SKATER_CATS, "skater")
    gk = _weights(cfg.get("goalie", {}), GOALIE_CATS, "goalie")
    digest = hashlib.sha1(json.dumps([sk, gk], sort_keys=True).encode()).hexdigest()[:8]
    return Scoring(sk, gk, _date(cfg.get("end_date")), digest)


def load_overrides(path: Path | None, players: pd.DataFrame) -> list[Override]:
    if path is None or not Path(path).exists():
        return []
    cfg = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    ids = set(players["player_id"])
    names = (players["first_name"].fillna("") + " " + players["last_name"].fillna("")).str.strip().str.lower()
    out = []
    for e in cfg.get("player", []):
        if "id" in e:
            pid = int(e["id"])
            if pid not in ids:
                raise ConfigError(f"unknown player id {pid}")
        else:
            hits = players.loc[names == str(e.get("name", "")).strip().lower(), "player_id"].tolist()
            if len(hits) != 1:
                raise ConfigError(f"name {e.get('name')!r} is {'ambiguous' if hits else 'not found'}: ids {hits}; use id")
            pid = int(hits[0])
        out.append(Override(pid, _date(e.get("out_until")), e.get("pp_share"), bool(e.get("exclude", False))))
    return out
