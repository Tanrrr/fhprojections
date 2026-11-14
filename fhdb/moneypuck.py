"""MoneyPuck shot data: download (comparison only) and load."""
import hashlib
import logging
import os
import zipfile
from pathlib import Path

import pandas as pd

from fhdb import endpoints, http

log = logging.getLogger(__name__)


def _dir(root: Path) -> Path:
    return Path(root) / "moneypuck"


def latest_path(root: Path, start_year: int) -> Path | None:
    vs = sorted(_dir(root).glob(f"shots_{start_year}.*.zip"))
    return vs[-1] if vs else None


def fetch_season(start_year: int, root: Path, fetched_at: str) -> Path | None:
    """Download if changed. Keeps only the latest file per season (comparison data; avoids ~20MB/day growth).
    Raises ValueError on a download that isn't a valid zip; the previous file is kept."""
    data = http.get_bytes(endpoints.moneypuck_shots(start_year))
    old = latest_path(root, start_year)
    if old and hashlib.sha256(old.read_bytes()).digest() == hashlib.sha256(data).digest():
        return None
    path = _dir(root) / f"shots_{start_year}.{fetched_at}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    try:
        with zipfile.ZipFile(tmp) as z:
            bad = z.testzip()
    except zipfile.BadZipFile as e:
        tmp.unlink()
        raise ValueError(f"MoneyPuck {start_year}: not a zip ({e})") from e
    if bad is not None:
        tmp.unlink()
        raise ValueError(f"MoneyPuck {start_year}: corrupt member {bad}")
    os.replace(tmp, path)
    if old and old != path:
        old.unlink()
    return path


def load_season(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), low_memory=False)
    gid = (df["season"].astype("int64") * 1_000_000 + df["game_id"].astype("int64")).rename("nhl_game_id")
    return pd.concat([df, gid], axis=1)
