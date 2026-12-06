from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from mwtrader.backtest.ledger import Ledger
from mwtrader.backtest.walk_forward import BacktestConfig, predict_walk_forward, simulate_bets
from mwtrader.data.synthetic import make_league
from mwtrader.evaluation.metrics import (
    block_bootstrap_roi,
    diebold_mariano,
    ece,
    holm,
    log_loss_rows,
    max_drawdown,
    required_bets,
)
from mwtrader.evaluation.report import evaluate, write_report
from mwtrader.execution.base import Order, RealExecutionDisabled, assert_real_execution_allowed
from mwtrader.execution.paper import PaperExecutionProvider


def test_ledger_no_double_settlement():
    lg = Ledger()
    t = datetime(2024, 1, 1, tzinfo=UTC)
    lg.deposit(t, 100)
    lg.stake(t, 10, "b1")
    lg.payout(t, 20, "b1")
    with pytest.raises(ValueError):
        lg.payout(t, 20, "b1")
    assert lg.balance == pytest.approx(110) == lg.recompute()


def test_ledger_cannot_overdraw():
    lg = Ledger()
    lg.deposit(datetime(2024, 1, 1, tzinfo=UTC), 5)
    with pytest.raises(ValueError):
        lg.stake(datetime(2024, 1, 1, tzinfo=UTC), 10, "x")


def test_real_execution_disabled_by_default(monkeypatch):
    monkeypatch.delenv("REAL_EXECUTION_ENABLED", raising=False)
    with pytest.raises(RealExecutionDisabled):
        assert_real_execution_allowed()


def test_paper_provider():
    fill = PaperExecutionProvider().place(Order(event_id="1", market="1x2", outcome="H", stake=10, odds=2.0,
                                                placed_at=datetime(2024, 1, 1, tzinfo=UTC)))
    assert fill.status == "filled" and fill.provider == "paper"


def test_metrics_basics():
    p = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
    y = np.array([0, 2])
    assert log_loss_rows(p, y).mean() == pytest.approx(-np.log(0.5))
    assert 0 <= ece(p, y) <= 1
    assert max_drawdown(np.array([100, 120, 90, 130])) == pytest.approx(0.25)
    assert required_bets(0.02) == 9604
    h = holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert h["a"]["reject_h0"] and not h["b"]["reject_h0"]


def test_diebold_mariano_detects_better_model():
    rng = np.random.default_rng(0)
    ref = rng.normal(1.0, 0.3, 2000)
    better = ref - 0.05 + rng.normal(0, 0.05, 2000)
    assert diebold_mariano(better, ref)["p_model_better"] < 0.01


def test_bootstrap_ci_contains_roi():
    rng = np.random.default_rng(1)
    s = np.full(500, 10.0)
    pr = np.where(rng.random(500) < 0.5, 10.0, -10.0)
    r = block_bootstrap_roi(s, pr, np.arange(500) // 5)
    assert r["ci_low"] <= r["roi"] <= r["ci_high"]


def test_end_to_end_no_leakage(tmp_path):
    df = make_league(n_teams=10, n_seasons=3, seed=4)
    start = df["date"].min() + pd.Timedelta(days=365)
    cfg = BacktestConfig(min_train_matches=60)
    preds = predict_walk_forward(df, start, None, cfg)
    assert preds["date"].min() >= start
    assert np.allclose(preds[["p_home", "p_draw", "p_away"]].sum(axis=1), 1.0)
    bets, equity = simulate_bets(preds, cfg)
    assert (bets["stake"] <= cfg.limits.max_stake_pct * equity["bankroll"].max() + 0.01).all()
    res = evaluate(preds, bets, equity)
    assert "vs_close" in res
    assert (write_report(res, bets, equity, tmp_path)).exists()


def test_invalid_odds_are_skipped():
    df = make_league(n_teams=10, n_seasons=3, seed=4)
    df.loc[df.index[-50:], "dec_h"] = 1.0
    df.loc[df.index[-50:], "dec_o25"] = np.nan
    start = df["date"].min() + pd.Timedelta(days=365)
    cfg = BacktestConfig(min_train_matches=60)
    bets, _ = simulate_bets(predict_walk_forward(df, start, None, cfg), cfg)
    assert not bets["idx"].isin(df.index[-50:]).any()
