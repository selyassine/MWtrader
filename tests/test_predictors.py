import numpy as np
import pandas as pd
import pytest

from mwtrader.backtest.walk_forward import BacktestConfig, predict_walk_forward, simulate_bets
from mwtrader.data.synthetic import make_league
from mwtrader.evaluation.report import evaluate, write_summary
from mwtrader.models.predictors import MODELS, EloPredictor, ShotsPredictor, make_predictor


@pytest.fixture(scope="module")
def league():
    return make_league(n_teams=10, n_seasons=3, seed=7)


@pytest.mark.parametrize("name", MODELS)
def test_each_model_predicts_valid_1x2(league, name):
    cfg = BacktestConfig(model=name, min_train_matches=60)
    start = league["date"].min() + pd.Timedelta(days=365)
    preds = predict_walk_forward(league, start, None, cfg)
    p = preds[["p_home", "p_draw", "p_away"]].to_numpy()
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6)
    assert (p > 0).all()


def test_elo_model_learns_home_favourite(league):
    lg = EloPredictor().prepare(league)
    model = EloPredictor().fit(lg, lg["date"].max())
    strong_home = model.predict(pd.Series({"elo_home": 1700, "elo_away": 1400}))
    weak_home = model.predict(pd.Series({"elo_home": 1400, "elo_away": 1700}))
    assert strong_home["p_home"] > weak_home["p_home"]
    assert np.isnan(strong_home["p_over25"])  # Elo ne prédit pas l'O/U


def test_shots_falls_back_to_goals_without_shot_data(league):
    no_shots = league.assign(hst=np.nan, ast=np.nan)
    pred = ShotsPredictor().fit(no_shots, no_shots["date"].max()).predict(no_shots.iloc[0])
    assert pred is not None and abs(pred["p_home"] + pred["p_draw"] + pred["p_away"] - 1) < 1e-9


def test_unknown_model():
    with pytest.raises(ValueError):
        make_predictor("magic")


def test_skip_first_days_blocks_early_bets(league):
    cfg = BacktestConfig(min_train_matches=60, skip_first_days=60)
    start = league["date"].min() + pd.Timedelta(days=365)
    preds = predict_walk_forward(league, start, None, cfg)
    bets, _ = simulate_bets(preds, cfg)
    if not bets.empty:
        season_start = preds.groupby("season")["date"].min()
        days = (bets["date"] - bets["idx"].map(preds["season"]).map(season_start)).dt.days
        assert (days >= 60).all()


def test_summary_table(league, tmp_path):
    start = league["date"].min() + pd.Timedelta(days=365)
    results = {}
    for m in ("dc", "elo"):
        cfg = BacktestConfig(model=m, min_train_matches=60)
        preds = predict_walk_forward(league, start, None, cfg)
        bets, eq = simulate_bets(preds, cfg)
        results[m] = evaluate(preds, bets, eq)
    text = write_summary(results, tmp_path).read_text(encoding="utf-8")
    assert "| dc |" in text and "| elo |" in text


def test_pinnacle_value_betting_on_soft_odds(league):
    from mwtrader.backtest.walk_forward import apply_decision_odds
    cfg = BacktestConfig(model="pinnacle", min_train_matches=60, decision_odds="soft")
    start = league["date"].min() + pd.Timedelta(days=365)
    preds = predict_walk_forward(league, start, None, cfg)
    assert np.allclose(preds[["p_home", "p_draw", "p_away"]].sum(axis=1), 1.0)
    swapped = apply_decision_odds(preds, "soft")
    assert (swapped["dec_h"] == preds["soft_h"]).all()
    bets, _ = simulate_bets(preds, cfg)
    assert not bets.empty
    with pytest.raises(ValueError):
        apply_decision_odds(preds, "magic")
