import numpy as np
import pytest
from pydantic import ValidationError

from mwtrader.risk.engine import Decision, MarketRequest, OutcomeQuote, PortfolioState, RiskEngine, RiskLimits
from mwtrader.risk.kelly import kelly_exclusive, kelly_single

STATE = PortfolioState(bankroll=1000, peak_bankroll=1000, open_exposure=0, day_start_bankroll=1000)


def req(quotes, **kw):
    base = {"event_id": "e1", "market": "1x2", "odds_age_minutes": 1, "model_validated": True, "inputs_complete": True}
    base.update(kw)
    return MarketRequest(quotes=[OutcomeQuote(outcome=o, probability=p, odds=od) for o, p, od in quotes], **base)


VALUE = [("H", 0.55, 2.05), ("D", 0.25, 3.40), ("A", 0.20, 4.00)]


def test_kelly_single():
    assert kelly_single(0.55, 2.0) == pytest.approx(0.10)
    assert kelly_single(0.40, 2.0) == 0.0


def test_kelly_exclusive_matches_single_when_one_positive():
    f = kelly_exclusive(np.array([0.55, 0.25, 0.20]), np.array([2.10, 3.40, 4.00]))
    assert f[0] == pytest.approx(kelly_single(0.55, 2.10))
    assert f[1] == f[2] == 0


def test_kelly_exclusive_two_positive_is_bounded():
    f = kelly_exclusive(np.array([0.45, 0.35, 0.20]), np.array([2.50, 3.20, 4.00]))
    assert np.all(f >= 0) and f.sum() < 1
    assert f[0] > 0 and f[1] > 0


def test_approve_value_bet_with_cap():
    out = RiskEngine().evaluate(req(VALUE), STATE)
    h = out[0]
    assert h.decision is Decision.APPROVE
    assert h.stake == pytest.approx(10.0)  # 1/4 Kelly = 3,9 % -> plafonné à 1 %
    assert out[1].decision is Decision.REJECT and "ev_insuffisante" in out[1].reasons


@pytest.mark.parametrize("kw,reason", [
    ({"odds_age_minutes": 45}, "cote_obsolete"),
    ({"model_validated": False}, "modele_non_valide"),
    ({"inputs_complete": False}, "donnees_incompletes"),
])
def test_global_rejections(kw, reason):
    out = RiskEngine().evaluate(req(VALUE, **kw), STATE)
    assert all(d.decision is Decision.REJECT for d in out)
    assert reason in out[0].reasons


def test_drawdown_stop():
    s = PortfolioState(bankroll=790, peak_bankroll=1000, open_exposure=0, day_start_bankroll=790)
    assert "arret_drawdown" in RiskEngine().evaluate(req(VALUE), s)[0].reasons


def test_daily_loss_stop():
    s = PortfolioState(bankroll=965, peak_bankroll=1000, open_exposure=0, day_start_bankroll=1000)
    assert "perte_journaliere_max" in RiskEngine().evaluate(req(VALUE), s)[0].reasons


def test_max_odds():
    out = RiskEngine().evaluate(req([("H", 0.30, 6.0), ("D", 0.30, 3.0), ("A", 0.40, 2.2)]), STATE)
    assert "cote_trop_haute" in out[0].reasons


def test_open_exposure_cap():
    s = PortfolioState(bankroll=1000, peak_bankroll=1000, open_exposure=100, day_start_bankroll=1000)
    out = RiskEngine().evaluate(req(VALUE), s)
    assert out[0].decision is Decision.REJECT and "exposition_max" in out[0].reasons


def test_deterministic():
    e = RiskEngine()
    assert e.evaluate(req(VALUE), STATE) == e.evaluate(req(VALUE), STATE)


def test_limits_are_frozen():
    with pytest.raises(ValidationError):
        RiskLimits().max_stake_pct = 0.5


def test_suspicious_ev_rejected():
    out = RiskEngine().evaluate(req([("H", 0.55, 2.40), ("D", 0.25, 3.40), ("A", 0.20, 4.00)]), STATE)
    assert out[0].decision is Decision.REJECT and "ev_suspecte" in out[0].reasons  # EV = +32 %
