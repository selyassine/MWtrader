import numpy as np
import pytest

from mwtrader.market.devig import devig, overround, proportional, shin
from mwtrader.market.ev import clv, expected_value


@pytest.mark.parametrize("method", ["shin", "proportional", "power"])
def test_devig_sums_to_one(method):
    p = devig(np.array([2.10, 3.40, 3.60]), method)
    assert p.sum() == pytest.approx(1.0)
    assert np.all(p > 0)


def test_no_margin_is_identity():
    odds = 1 / np.array([0.5, 0.3, 0.2])
    for m in ("shin", "proportional", "power"):
        np.testing.assert_allclose(devig(odds, m), [0.5, 0.3, 0.2], atol=1e-9)


def test_shin_shades_longshot_more_than_proportional():
    # biais favori-outsider : Shin retire plus de marge à l'outsider
    odds = np.array([1.30, 5.50, 11.0])
    assert shin(odds)[2] < proportional(odds)[2]
    assert shin(odds)[0] > proportional(odds)[0]


def test_overround():
    assert overround(np.array([1.90, 1.90])) == pytest.approx(2 / 1.9 - 1)


def test_ev_and_clv():
    assert expected_value(0.55, 2.0) == pytest.approx(0.10)
    assert clv(2.10, 0.5) == pytest.approx(np.log(1.05))


def test_invalid_odds():
    with pytest.raises(ValueError):
        devig(np.array([1.0, 2.0]))
