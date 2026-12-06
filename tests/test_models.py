import numpy as np
import pandas as pd
import pytest

from mwtrader.data.synthetic import make_league
from mwtrader.models.dixon_coles import DixonColes, markets_from_matrix, score_matrix
from mwtrader.models.elo import Elo


def test_score_matrix_is_distribution():
    m = score_matrix(1.5, 1.1, rho=-0.1)
    assert m.sum() == pytest.approx(1.0)
    mk = markets_from_matrix(m)
    assert mk["p_home"] + mk["p_draw"] + mk["p_away"] == pytest.approx(1.0)
    assert mk["p_over25"] + mk["p_under25"] == pytest.approx(1.0)


def test_rho_zero_is_independent_poisson():
    m = score_matrix(1.4, 1.0, rho=0.0)
    from scipy.stats import poisson
    assert m[2, 1] == pytest.approx(poisson.pmf(2, 1.4) * poisson.pmf(1, 1.0), rel=1e-6)


def test_dixon_coles_recovers_truth():
    df = make_league(n_seasons=3, seed=1)
    ref = df["date"].max() + pd.Timedelta(days=1)
    model = DixonColes(xi=0.0).fit(df, ref_date=ref)
    assert model.converged_
    last = df[df["season"] == "S2"]
    pred = np.array([[*model.predict(r.home, r.away).values()][:3] for r in last.itertuples()])
    true = last[["true_h", "true_d", "true_a"]].to_numpy()
    assert np.abs(pred - true).mean() < 0.05
    assert -0.3 < model.rho < 0.1


def test_fit_converges_on_small_league():
    df = make_league(n_teams=6, n_seasons=1, seed=2)
    m = DixonColes(xi=0.002).fit(df)
    assert m.converged_
    n = len(m.teams_)
    assert abs(m.params_[:n].sum()) < 1e-2  # contrainte somme(att) = 0


def test_unknown_team_returns_none():
    df = make_league(n_teams=6, n_seasons=1, seed=3)
    assert DixonColes().fit(df).predict("Inconnu", "Team01") is None


def test_elo_no_leakage_and_direction():
    df = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-08"]),
                       "home": ["A", "A"], "away": ["B", "B"], "fthg": [3, 0], "ftag": [0, 0]})
    out = Elo().pre_match_ratings(df)
    assert out["elo_home"].iloc[0] == 1500  # avant le 1er match
    assert out["elo_home"].iloc[1] > out["elo_away"].iloc[1]
