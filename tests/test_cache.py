from fhdb import cache


def test_unchanged_content_does_not_create_version(tmp_path):
    assert cache.write_version(tmp_path, "s/g/pbp", {"a": 1}, "20261101T000000") is not None
    assert cache.write_version(tmp_path, "s/g/pbp", {"a": 1}, "20261102T000000") is None
    assert len(list(tmp_path.glob("s/g/pbp.*.json.gz"))) == 1


def test_changed_content_adds_version_and_latest_wins(tmp_path):
    cache.write_version(tmp_path, "s/g/pbp", {"a": 1}, "20261101T000000")
    cache.write_version(tmp_path, "s/g/pbp", {"a": 2}, "20261102T000000")
    assert len(list(tmp_path.glob("s/g/pbp.*.json.gz"))) == 2
    assert cache.read_latest(tmp_path, "s/g/pbp") == {"a": 2}


def test_missing_returns_none(tmp_path):
    assert cache.read_latest(tmp_path, "s/g/pbp") is None


def test_same_timestamp_new_content_adds_version(tmp_path):
    cache.write_version(tmp_path, "s/g/pbp", {"a": 1}, "20261101T000000")
    assert cache.write_version(tmp_path, "s/g/pbp", {"a": 2}, "20261101T000000") is not None
    assert cache.read_latest(tmp_path, "s/g/pbp") == {"a": 2}


def test_corrupt_latest_falls_back_and_is_not_cached(tmp_path):
    cache.write_version(tmp_path, "s/g/pbp", {"a": 1}, "20261101T000000")
    (tmp_path / "s/g/pbp.20261102T000000.json.gz").write_bytes(b"\x1f\x8b truncated")
    assert cache.read_latest(tmp_path, "s/g/pbp") == {"a": 1}
    (tmp_path / "s/g/pbp.20261101T000000.json.gz").unlink()
    assert cache.read_latest(tmp_path, "s/g/pbp") is None and not cache.has(tmp_path, "s/g/pbp")
