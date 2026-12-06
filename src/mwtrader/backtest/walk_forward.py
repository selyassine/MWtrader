"""Backtest chronologique (walk-forward) : prédiction, mise, règlement.

Règles anti-fuite :
- le modèle utilisé pour un match n'a vu que des matchs joués AVANT la date du bloc ;
- la mise se fait à la cote de DÉCISION, jamais à la cote de clôture ;
- la cote de clôture ne sert qu'à l'évaluation (référence marché, CLV).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
import pandas as pd

from mwtrader.backtest.ledger import Ledger
from mwtrader.models.predictors import Predictor, make_predictor
from mwtrader.risk.engine import Decision, MarketRequest, OutcomeQuote, PortfolioState, RiskEngine, RiskLimits

PROB_COLS = ["p_home", "p_draw", "p_away", "p_over25", "p_under25"]


@dataclass
class BacktestConfig:
    refit_days: int = 7
    window_days: int = 3 * 365
    min_train_matches: int = 250
    xi: float = 0.0018
    fit_rho: bool = True
    model: str = "dc"                 # dc, shots, elo, blend
    skip_first_days: int = 0          # pas de pari en début de saison (0 = désactivé)
    decision_odds: str = "default"    # default (B365 puis moyenne), soft (meilleur bookmaker grand public), max
    initial_bankroll: float = 1000.0
    markets: tuple[str, ...] = ("1x2", "ou25")
    limits: RiskLimits = field(default_factory=RiskLimits)


def predict_walk_forward(df: pd.DataFrame, start: str | pd.Timestamp, end: str | pd.Timestamp | None,
                         cfg: BacktestConfig) -> pd.DataFrame:
    start = pd.Timestamp(start)
    end = pd.Timestamp(end) if end is not None else df["date"].max()
    out = []
    for _league, lg in df.groupby("league"):
        lg = lg.sort_values("date")
        target = lg[(lg["date"] >= start) & (lg["date"] <= end)]
        if target.empty:
            continue
        predictor: Predictor = make_predictor(cfg.model, cfg.xi, cfg.fit_rho)
        lg = predictor.prepare(lg)
        target = lg.loc[target.index]
        block_starts = pd.date_range(start, end + pd.Timedelta(days=cfg.refit_days), freq=f"{cfg.refit_days}D")
        for b0, b1 in pairwise(block_starts):
            block = target[(target["date"] >= b0) & (target["date"] < b1)]
            if block.empty:
                continue
            train = lg[(lg["date"] < b0) & (lg["date"] >= b0 - pd.Timedelta(days=cfg.window_days))]
            if len(train) < cfg.min_train_matches:
                continue
            predictor.fit(train, b0)
            for idx, row in lg.loc[block.index].iterrows():
                pred = predictor.predict(row)
                if pred is not None:
                    out.append({"idx": idx, **pred})
    if not out:
        raise ValueError("Aucune prédiction : historique insuffisant avant la date de début.")
    preds = pd.DataFrame(out).set_index("idx")
    return df.loc[preds.index].join(preds)


def _markets(row: pd.Series, cfg: BacktestConfig) -> list[tuple[str, list[tuple[str, float, float, int]]]]:
    """(marché, [(issue, proba, cote_décision, gagnante 0/1)])."""
    res = []
    hg, ag = row["fthg"], row["ftag"]

    def valid(*cols: str) -> bool:  # cote manquante ou aberrante (<= 1) : marché ignoré
        v = np.array([row[c] for c in cols], dtype=float)
        return bool(np.isfinite(v).all() and (v > 1.0).all())

    def has_probs(*cols: str) -> bool:  # ex. le modèle Elo ne prédit pas l'O/U
        return bool(np.isfinite(np.array([row[c] for c in cols], dtype=float)).all())

    if "1x2" in cfg.markets and valid("dec_h", "dec_d", "dec_a") and has_probs("p_home", "p_draw", "p_away"):
        win = "H" if hg > ag else "D" if hg == ag else "A"
        res.append(("1x2", [("H", row["p_home"], row["dec_h"], int(win == "H")),
                            ("D", row["p_draw"], row["dec_d"], int(win == "D")),
                            ("A", row["p_away"], row["dec_a"], int(win == "A"))]))
    if "ou25" in cfg.markets and valid("dec_o25", "dec_u25") and has_probs("p_over25", "p_under25"):
        over = int(hg + ag > 2)
        res.append(("ou25", [("O", row["p_over25"], row["dec_o25"], over),
                             ("U", row["p_under25"], row["dec_u25"], 1 - over)]))
    return res


DECISION_SOURCES = ("default", "soft", "max")


def apply_decision_odds(preds: pd.DataFrame, source: str) -> pd.DataFrame:
    """Choisit les cotes auxquelles on mise : `soft` = meilleure cote parmi B365, BW, IW, WH, VC."""
    if source == "default":
        return preds
    if source not in DECISION_SOURCES:
        raise ValueError(f"Source de cotes inconnue : {source}")
    out = preds.copy()
    for k in ("h", "d", "a", "o25", "u25"):
        out[f"dec_{k}"] = out[f"{source}_{k}"]
    return out


def simulate_bets(preds: pd.DataFrame, cfg: BacktestConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simule les mises jour par jour. Retourne (paris, courbe de capital par jour)."""
    preds = apply_decision_odds(preds, cfg.decision_odds)
    engine = RiskEngine(cfg.limits)
    ledger = Ledger()
    t0 = preds["date"].min().to_pydatetime()
    ledger.deposit(t0, cfg.initial_bankroll)
    peak = cfg.initial_bankroll
    bets, equity = [], []

    played = preds.dropna(subset=["fthg", "ftag"])
    if cfg.skip_first_days > 0:
        season_start = played.groupby(["league", "season"])["date"].transform("min")
        played = played.assign(_bettable=(played["date"] - season_start).dt.days >= cfg.skip_first_days)
    else:
        played = played.assign(_bettable=True)

    for day, games in played.groupby("date"):
        ts = day.to_pydatetime()
        day_start = ledger.balance
        open_exp = 0.0
        pending = []
        for idx, row in games[games["_bettable"]].iterrows():
            for market, quotes in _markets(row, cfg):
                req = MarketRequest(
                    event_id=str(idx), market=market,
                    quotes=[OutcomeQuote(outcome=o, probability=float(np.clip(p, 0, 1)), odds=float(od))
                            for o, p, od, _ in quotes],
                    odds_age_minutes=0, model_validated=True, inputs_complete=True)
                state = PortfolioState(bankroll=ledger.balance, peak_bankroll=peak,
                                       open_exposure=open_exp, day_start_bankroll=day_start)
                for dec, (o, p, od, won) in zip(engine.evaluate(req, state), quotes, strict=True):
                    if dec.decision is Decision.APPROVE:
                        ref = f"{idx}-{market}-{o}"
                        ledger.stake(ts, dec.stake, ref)
                        open_exp += dec.stake
                        pending.append((ref, dec.stake, od, won))
                        bets.append({"idx": idx, "date": day, "league": row["league"],
                                     "home": row["home"], "away": row["away"], "market": market,
                                     "outcome": o, "prob": p, "odds": od, "ev": dec.expected_value,
                                     "stake": dec.stake, "won": won})
        for ref, stake, od, won in pending:
            ledger.payout(ts, stake * od if won else 0.0, ref)
        peak = max(peak, ledger.balance)
        equity.append({"date": day, "bankroll": ledger.balance})

    bets_df = pd.DataFrame(bets)
    if not bets_df.empty:
        bets_df["profit"] = np.where(bets_df["won"] == 1, bets_df["stake"] * (bets_df["odds"] - 1), -bets_df["stake"])
    assert abs(ledger.balance - ledger.recompute()) < 1e-6, "Registre incohérent"
    return bets_df, pd.DataFrame(equity)
