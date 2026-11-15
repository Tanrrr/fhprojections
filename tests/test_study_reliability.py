import numpy as np

from fhdb.study_reliability import persistence, reliability
from tests.study_synth import make_rate_panel


def test_k_recovered_poisson():
    p = make_rate_panel()
    r = reliability(p[p.season == 20212022], "num", "den")
    true_k = 0.02 / 0.008 ** 2
    assert abs(r["K_mom"] / true_k - 1) < 0.25 and abs(r["K_split"] / true_k - 1) < 0.35
    assert 0.85 < r["overdispersion"] < 1.15


def test_overdispersion_not_mistaken_for_talent():
    p = make_rate_panel(dispersion=2.0)
    r = reliability(p[p.season == 20212022], "num", "den")
    true_k = 2.0 * 0.02 / 0.008 ** 2
    assert r["overdispersion"] > 1.6 and abs(r["K_mom"] / true_k - 1) < 0.30


def test_persistence_recovers_rho():
    p = make_rate_panel(rho=0.8)
    K = reliability(p, "num", "den")["K_mom"]
    assert abs(persistence(p, "num", "den", K)["rho"] - 0.8) < 0.12


def test_traded_player_is_one_group():
    p = make_rate_panel(n_players=50).assign(team_id=10)
    p.loc[(p.player_id == 0) & (p.game_id % 2 == 0), "team_id"] = 20  # player 0 traded back and forth
    assert reliability(p, "num", "den")["n"] == reliability(p.drop(columns="team_id"), "num", "den")["n"] == 100


def test_zero_exposure_groups_dropped():
    p = make_rate_panel(n_players=50)
    p.loc[p.player_id == 0, "den"] = 0
    r = reliability(p, "num", "den")
    assert np.isfinite([r["K_mom"], r["K_split"], r["mean"]]).all() and r["n"] == 98  # player 0's two seasons dropped


def test_mixed_exposure_k_split_and_rho_unbiased():
    p = make_rate_panel(exposure_spread=0.8, rho=0.8, n_players=600)
    one = p[p.season == 20212022]
    r = reliability(one, "num", "den")
    true_k = 0.02 / 0.008 ** 2
    assert abs(r["K_split"] / true_k - 1) < 0.25
    assert abs(persistence(p, "num", "den", r["K_mom"])["rho"] - 0.8) < 0.08


def test_no_talent_signal_gives_no_k_and_sane_rho():
    p = make_rate_panel(talent_sd=1e-6, n_players=200)
    r = reliability(p, "num", "den")
    assert np.isnan(r["K_mom"])
    rho = persistence(p, "num", "den", r["K_split"])["rho"]
    assert np.isnan(rho) or abs(rho) <= 1.5
