from datetime import date

import pandas as pd
import pytest

from fhdb.proj_config import ConfigError, Override, load_overrides, load_scoring


def test_scoring_defaults_and_unknown_key(tmp_path):
    f = tmp_path / "s.toml"
    f.write_text('end_date = "2027-03-30"\n[skater]\nG = 3\nA = 2\n[goalie]\nW = 4\n')
    s = load_scoring(f)
    assert s.skater["G"] == 3 and s.skater["HIT"] == 0 and s.end_date == date(2027, 3, 30)
    f.write_text("[skater]\nGOALZ = 1\n")
    with pytest.raises(ConfigError, match="unknown skater categories"):
        load_scoring(f)


def test_override_name_matching(tmp_path):
    players = pd.DataFrame({"player_id": [1, 2, 3], "first_name": ["Sebastian", "Sebastian", "Connor"],
                            "last_name": ["Aho", "Aho", "McDavid"]})
    f = tmp_path / "o.toml"
    f.write_text('[[player]]\nname = "connor mcdavid"\nout_until = "2026-12-01"\n')
    assert load_overrides(f, players) == [Override(3, date(2026, 12, 1), None, False)]
    f.write_text('[[player]]\nname = "Sebastian Aho"\nexclude = true\n')
    with pytest.raises(ConfigError, match="ambiguous"):
        load_overrides(f, players)
    f.write_text('[[player]]\nid = 99\nexclude = true\n')
    with pytest.raises(ConfigError, match="unknown player id"):
        load_overrides(f, players)
