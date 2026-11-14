"""Throttled JSON GET with retry. ponytail: module-global throttle, single-threaded use only."""
import json
import time

import requests

MIN_INTERVAL_S = 1.0
ATTEMPTS = 5
_last_call = 0.0
_session = requests.Session()
_session.headers["User-Agent"] = "fhdb-research/0.1"


def _throttle() -> None:
    global _last_call
    wait = MIN_INTERVAL_S - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.monotonic()


def get_bytes(url: str) -> bytes:
    last_err = None
    for attempt in range(ATTEMPTS):
        _throttle()
        try:
            r = _session.get(url, timeout=30)
            if r.status_code == 429 or r.status_code >= 500:
                last_err = f"HTTP {r.status_code}"
            else:
                r.raise_for_status()
                return r.content
        except requests.RequestException as e:
            if getattr(e, "response", None) is not None and e.response.status_code < 500 and e.response.status_code != 429:
                raise RuntimeError(f"GET {url} failed: {e}") from e
            last_err = str(e)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"GET {url} failed after {ATTEMPTS} attempts: {last_err}")


def get_json(url: str) -> dict:
    return json.loads(get_bytes(url))
