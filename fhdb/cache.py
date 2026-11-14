"""Versioned, append-only raw cache: {root}/{rel}.{fetched_at}[_n].json.gz. Never overwrites; writes are atomic."""
import gzip
import json
import logging
import os
import zlib
from pathlib import Path

log = logging.getLogger(__name__)


def _versions(root: Path, rel: str) -> list[Path]:
    p = Path(root) / rel
    return sorted(p.parent.glob(f"{p.name}.*.json.gz")) if p.parent.exists() else []


def _canon(data) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def read_latest(root: Path, rel: str):
    """Newest readable version; unreadable (e.g. truncated) files are skipped with a warning."""
    for path in reversed(_versions(root, rel)):
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, EOFError, zlib.error, json.JSONDecodeError, UnicodeDecodeError) as e:
            log.warning("unreadable cache file %s: %s", path, e)
    return None


def has(root: Path, rel: str) -> bool:
    return read_latest(root, rel) is not None


def write_version(root: Path, rel: str, data, fetched_at: str) -> Path | None:
    text = _canon(data)
    latest = read_latest(root, rel)
    if latest is not None and _canon(latest) == text:
        return None
    path = Path(root) / f"{rel}.{fetched_at}.json.gz"
    n = 0
    while path.exists():  # same-run re-fetch with new content: suffix sorts after the bare stamp
        n += 1
        path = Path(root) / f"{rel}.{fetched_at}_{n}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)
    return path
