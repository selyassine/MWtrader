"""Ligne de commande MWtrader.

    mwtrader demo                         backtest sur un championnat synthétique
    mwtrader quality --data-dir data/raw  taux de remplissage des CSV
    mwtrader backtest --data-dir data/raw --start 2022-07-01 --end 2024-06-30 --model shots
    mwtrader compare --data-dir data/raw --start 2022-07-01 --end 2024-06-30   # tous les modèles
    mwtrader predict --data-dir data/raw --league E0 --home Arsenal --away Chelsea
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from mwtrader.backtest.walk_forward import DECISION_SOURCES, BacktestConfig, predict_walk_forward, simulate_bets
from mwtrader.data.loader import load_dir, quality_report
from mwtrader.evaluation.report import evaluate, verdict, write_report, write_summary
from mwtrader.models.dixon_coles import DixonColes
from mwtrader.models.predictors import MODELS
from mwtrader.risk.engine import RiskLimits


def _run(df: pd.DataFrame, start: str, end: str | None, out: str, cfg: BacktestConfig) -> dict:
    print(f"[{cfg.model}] Prédictions walk-forward de {start} à {end or 'la fin'}…")
    preds = predict_walk_forward(df, start, end, cfg)
    print(f"  {len(preds)} matchs prédits. Simulation des mises…")
    bets, equity = simulate_bets(preds, cfg)
    res = evaluate(preds, bets, equity)
    res["model"] = cfg.model
    path = write_report(res, bets, equity, out)
    print(f"  {len(bets)} paris simulés. Capital final : {equity['bankroll'].iloc[-1]:.2f}")
    print(f"Verdict : {verdict(res)}")
    print(f"Rapport : {path}")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mwtrader", description="MWtrader Alpha — moteur quantitatif football")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="Backtest sur données synthétiques")
    d.add_argument("--out", default="reports/demo")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--market-noise", type=float, default=0.06,
                   help="Bruit des cotes de décision synthétiques (plus haut = marché moins efficient)")

    q = sub.add_parser("quality", help="Contrôle des CSV football-data")
    q.add_argument("--data-dir", default="data/raw")

    b = sub.add_parser("backtest", help="Backtest walk-forward sur données réelles")
    b.add_argument("--data-dir", default="data/raw")
    b.add_argument("--leagues", nargs="*", default=None, help="ex. E0 SP1 I1 D1 F1")
    b.add_argument("--start", required=True)
    b.add_argument("--end", default=None)
    b.add_argument("--out", default="reports/backtest")
    b.add_argument("--bankroll", type=float, default=1000.0)
    b.add_argument("--no-rho", action="store_true", help="Poisson indépendant (référence)")
    b.add_argument("--model", choices=MODELS, default="dc")
    b.add_argument("--skip-first-days", type=int, default=0, help="pas de pari en début de saison")
    b.add_argument("--decision-odds", choices=DECISION_SOURCES, default="default",
                   help="cotes jouées : default, soft (meilleur bookmaker grand public), max")
    b.add_argument("--min-ev", type=float, default=0.03)

    c = sub.add_parser("compare", help="Backtest de tous les modèles et tableau comparatif")
    c.add_argument("--data-dir", default="data/raw")
    c.add_argument("--leagues", nargs="*", default=None)
    c.add_argument("--start", required=True)
    c.add_argument("--end", default=None)
    c.add_argument("--out", default="reports/compare")
    c.add_argument("--models", nargs="*", choices=MODELS, default=list(MODELS))
    c.add_argument("--skip-first-days", type=int, default=0)
    c.add_argument("--decision-odds", choices=DECISION_SOURCES, default="default")
    c.add_argument("--min-ev", type=float, default=0.03)

    lv = sub.add_parser("live", help="Paper trading en direct (The Odds API, ODDS_API_KEY)")
    lv.add_argument("--state", default="state")
    lv.add_argument("--sports", nargs="*", default=None)
    lv.add_argument("--no-bets", action="store_true", help="relever les cotes sans parier")
    lv.add_argument("--min-ev", type=float, default=0.02)
    lv.add_argument("--mode", choices=["full", "close"], default="full",
                    help="full : tous les championnats ; close : relevé de clôture des paris imminents")

    ls = sub.add_parser("live-sports", help="Liste les championnats de football disponibles sur The Odds API")
    ls.add_argument("--out", default=None)

    p = sub.add_parser("predict", help="Probabilités pour un match à venir")
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--league", required=True)
    p.add_argument("--home", required=True)
    p.add_argument("--away", required=True)

    a = ap.parse_args(argv)

    if a.cmd == "demo":
        from mwtrader.data.synthetic import make_league
        df = make_league(seed=a.seed, decision_noise=a.market_noise)
        start = df["date"].min() + pd.Timedelta(days=2 * 365)
        _run(df, str(start.date()), None, a.out, BacktestConfig())
    elif a.cmd == "quality":
        print(quality_report(load_dir(a.data_dir)).to_string())
    elif a.cmd == "backtest":
        df = load_dir(a.data_dir, a.leagues)
        cfg = BacktestConfig(initial_bankroll=a.bankroll, fit_rho=not a.no_rho, model=a.model,
                             skip_first_days=a.skip_first_days, decision_odds=a.decision_odds,
                             limits=RiskLimits(min_ev=a.min_ev))
        _run(df, a.start, a.end, a.out, cfg)
    elif a.cmd == "compare":
        df = load_dir(a.data_dir, a.leagues)
        results = {m: _run(df, a.start, a.end, f"{a.out}/{m}",
                           BacktestConfig(model=m, skip_first_days=a.skip_first_days,
                                          decision_odds=a.decision_odds, limits=RiskLimits(min_ev=a.min_ev)))
                   for m in a.models}
        path = write_summary(results, a.out)
        print(f"Tableau comparatif : {path}")
        print(path.read_text(encoding="utf-8"))
    elif a.cmd == "live":
        from mwtrader.live.runner import run
        log = run(a.state, a.sports, place_bets=not a.no_bets, min_ev=a.min_ev, mode=a.mode)
        from mwtrader.live.dashboard import build
        build(a.state)
        print(json.dumps(log, indent=2, default=str))
        if log["errors"] and not log["sports"] and a.mode == "full":
            return 1
    elif a.cmd == "live-sports":
        from mwtrader.live.odds_api import OddsApiClient
        client = OddsApiClient()
        soccer = [s for s in client.sports() if s["group"] == "Soccer"]
        for s in soccer:
            print(f"{s['key']:45s} {s['title']}")
        if a.out:
            Path(a.out).write_text(json.dumps(soccer, indent=2), encoding="utf-8")
    elif a.cmd == "predict":
        df = load_dir(a.data_dir, [a.league])
        ref = df["date"].max() + pd.Timedelta(days=1)
        train = df[df["date"] >= ref - pd.Timedelta(days=3 * 365)]
        pred = DixonColes().fit(train, ref_date=ref).predict(a.home, a.away)
        if pred is None:
            print("Équipe inconnue dans l'historique (vérifier l'orthographe du CSV).", file=sys.stderr)
            return 1
        for k, v in pred.items():
            print(f"{k:10s} {v:6.3f}   cote équitable {1 / v:6.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
