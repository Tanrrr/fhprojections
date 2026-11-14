"""Versioned, append-only raw cache: {root}/{rel}.{fetched_at}.json.gz. Never overwrites."""
import gzip
import json
from pathlib import Path


def _versions(root: Path, rel: str) -> list[Path]:
    p = Path(root) / rel
    return sorted(p.parent.glob(f"{p.name}.*.json.gz")) if p.parent.exists() else []


def _canon(data) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def read_latest(root: Path, rel: str):
    vs = _versions(root, rel)
    if not vs:
        return None
    with gzip.open(vs[-1], "rt", encoding="utf-8") as f:
        return json.load(f)


def has(root: Path, rel: str) -> bool:
    return bool(_versions(root, rel))


def write_version(root: Path, rel: str, data, fetched_at: str) -> Path | None:
    text = _canon(data)
    latest = read_latest(root, rel)
    if latest is not None and _canon(latest) == text:
        return None
    path = Path(root) / f"{rel}.{fetched_at}.json.gz"
    if path.exists():  # same-second re-fetch with new content: never overwrite
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(text)
    return path
