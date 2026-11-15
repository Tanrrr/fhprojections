from datetime import date

import pytest

from fhdb.study import StudyError, analyse, run
from tests.study_helpers import fixture_db
from tests.study_synth import make_everything


def test_analyse_end_to_end_synthetic():
    out = analyse(*make_everything())
    for k in ("rink_bias", "stat_reliability", "stat_persistence", "ros_validation", "age_curve",
              "league_equivalency", "prospect_model", "goalie_findings"):  # prospect_effect cells need n >= 30
        assert k in out and len(out[k]) > 0, k
    assert {"F", "D", "G", "team"} <= set(out["stat_reliability"].position)


def test_refuses_with_too_few_seasons(tmp_path):
    db = fixture_db(tmp_path, [2023020007])
    with pytest.raises(StudyError, match="need 5 completed seasons"):
        run(db, tmp_path / "r.md", date(2026, 11, 14))
