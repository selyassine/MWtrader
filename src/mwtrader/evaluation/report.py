"""Évaluation complète d'un backtest et rapport HTML."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from mwtrader.evaluation.metrics import (
    block_bootstrap_roi,
    brier_rows,
    diebold_mariano,
    ece,
    holm,
    log_loss_rows,
    max_drawdown,
    reliability_table,
)
from mwtrader.market.devig import devig_frame
from mwtrader.market.ev import clv


def evaluate(preds: pd.DataFrame, bets: pd.DataFrame, equity: pd.DataFrame,
             devig_method: str = "shin") -> dict:
    played = preds.dropna(subset=["fthg", "ftag"])
    res: dict = {"n_matches": len(played)}

    # ---- 1X2 : modèle vs marché (décision et clôture)
    y = np.select([played["fthg"] > played["ftag"], played["fthg"] == played["ftag"]], [0, 1], 2)
    model_p = played[["p_home", "p_draw", "p_away"]].to_numpy()
    res["model_1x2"] = {"log_loss": float(log_loss_rows(model_p, y).mean()),
                        "brier": float(brier_rows(model_p, y).mean()),
                        "ece": ece(model_p, y)}
    for ref in ("dec", "close"):
        mkt = devig_frame(played[[f"{ref}_h", f"{ref}_d", f"{ref}_a"]].to_numpy(), devig_method)
        ok = np.isfinite(mkt).all(axis=1)
        if ok.sum() < 30:
            res[f"vs_{ref}"] = {"n": int(ok.sum()), "note": "trop peu de cotes"}
            continue
        ll_m = log_loss_rows(model_p[ok], y[ok])
        ll_k = log_loss_rows(mkt[ok], y[ok])
        res[f"vs_{ref}"] = {"n": int(ok.sum()),
                            "log_loss_model": float(ll_m.mean()), "log_loss_market": float(ll_k.mean()),
                            "brier_market": float(brier_rows(mkt[ok], y[ok]).mean()),
                            "ece_market": ece(mkt[ok], y[ok]),
                            "diebold_mariano": diebold_mariano(ll_m, ll_k)}

    # ---- Par championnat : modèle vs clôture
    close_all = devig_frame(played[["close_h", "close_d", "close_a"]].to_numpy(), devig_method)
    by_league = {}
    for lg in sorted(played["league"].unique()):
        m = (played["league"] == lg).to_numpy() & np.isfinite(close_all).all(axis=1)
        if m.sum() < 100:
            continue
        ll_m = log_loss_rows(model_p[m], y[m])
        ll_k = log_loss_rows(close_all[m], y[m])
        dm = diebold_mariano(ll_m, ll_k)
        mk = played.loc[m, ["close_h", "close_d", "close_a"]].to_numpy()
        by_league[lg] = {"n": int(m.sum()), "log_loss_model": float(ll_m.mean()),
                         "log_loss_market": float(ll_k.mean()), "diff": dm["mean_diff"],
                         "p_model_better": dm["p_model_better"],
                         "overround": float(np.mean((1 / mk).sum(axis=1) - 1))}
    res["by_league"] = by_league

    # ---- Paris
    if bets.empty:
        res["betting"] = {"n_bets": 0}
    else:
        by_market, pvals = {}, {}
        for m, g in bets.groupby("market"):
            boot = block_bootstrap_roi(g["stake"], g["profit"], g["date"].astype("int64"))
            # p-valeur unilatérale approximative du ROI > 0 (par pari, mises inégales ignorées)
            r = g["profit"] / g["stake"]
            se = r.std(ddof=1) / np.sqrt(len(r)) if len(r) > 1 else np.inf
            p = float(norm.sf(r.mean() / se)) if np.isfinite(se) and se > 0 else 1.0
            pvals[m] = p
            by_market[m] = {**boot, "staked": float(g["stake"].sum()), "profit": float(g["profit"].sum()),
                            "mean_ev_claimed": float(g["ev"].mean()), "hit_rate": float(g["won"].mean()),
                            "p_roi_positive": p}
        by_lg_bets = {lg: {"n_bets": len(g), "staked": float(g["stake"].sum()),
                           "profit": float(g["profit"].sum()),
                           "roi": float(g["profit"].sum() / g["stake"].sum())}
                      for lg, g in bets.groupby("league")}
        res["betting"] = {"by_market": by_market, "by_league": by_lg_bets, "holm": holm(pvals),
                          "max_drawdown": max_drawdown(equity["bankroll"].to_numpy()),
                          "final_bankroll": float(equity["bankroll"].iloc[-1])}
        # CLV sur 1X2 : cote prise vs probabilité équitable de clôture
        b = bets[bets["market"] == "1x2"].join(preds[["close_h", "close_d", "close_a"]], on="idx")
        if not b.empty:
            close = devig_frame(b[["close_h", "close_d", "close_a"]].to_numpy(), devig_method)
            col = b["outcome"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
            fair = close[np.arange(len(b)), col]
            ok = np.isfinite(fair)
            if ok.any():
                c = clv(b["odds"].to_numpy()[ok], fair[ok])
                bets.loc[b.index[ok], "clv"] = c  # CLV par pari, pour les analyses par saison
                se_c = c.std(ddof=1) / np.sqrt(len(c)) if len(c) > 1 else np.inf
                res["betting"]["clv_1x2"] = {"mean_log_clv": float(c.mean()), "share_positive": float((c > 0).mean()),
                                             "ci_low": float(c.mean() - 1.96 * se_c),
                                             "ci_high": float(c.mean() + 1.96 * se_c),
                                             "p_clv_positive": float(norm.sf(c.mean() / se_c)) if se_c > 0 else 1.0,
                                             "n": int(ok.sum())}
    res["reliability_1x2"] = reliability_table(model_p, y).to_dict(orient="records")
    return res


def verdict(res: dict, alpha: float = 0.05) -> str:
    vs = res.get("vs_close", {})
    dm = vs.get("diebold_mariano")
    if not dm:
        return "Pas de cotes de clôture : comparaison au marché impossible."
    if dm["mean_diff"] < 0 and dm["p_model_better"] < alpha:
        return "Le modèle bat le marché de clôture (log-loss, p < 0,05). Passer au paper trading en direct."
    return ("Le modèle ne bat pas le marché de clôture. Ne pas engager d'argent réel : "
            "améliorer le modèle ou tester des marchés moins efficients.")


def write_report(res: dict, bets: pd.DataFrame, equity: pd.DataFrame, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    bets.to_csv(out / "bets.csv", index=False)
    equity.to_csv(out / "equity.csv", index=False)

    def kv_table(d: dict) -> str:
        rows = "".join(f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(_fmt(v))}</td></tr>"
                       for k, v in d.items() if not isinstance(v, (dict, list)))
        return f"<table>{rows}</table>"

    sections = [f"<h1>MWtrader — rapport de backtest</h1><p class='verdict'>{html.escape(verdict(res))}</p>",
                f"<h2>Modèle 1X2</h2>{kv_table(res['model_1x2'])}"]
    for ref, label in (("vs_dec", "Comparaison au marché (cotes de décision)"),
                       ("vs_close", "Comparaison au marché (cotes de clôture)")):
        if ref in res:
            d = res[ref]
            sections.append(f"<h2>{label}</h2>{kv_table(d)}"
                            + (kv_table(d["diebold_mariano"]) if "diebold_mariano" in d else ""))
    bet = res.get("betting", {})
    for m, d in bet.get("by_market", {}).items():
        sections.append(f"<h2>Paris — {m}</h2>{kv_table(d)}")
    if "max_drawdown" in bet:
        sections.append(f"<h2>Portefeuille</h2>{kv_table({k: v for k, v in bet.items() if k != 'by_market'})}")
        if "clv_1x2" in bet:
            sections.append(f"<h3>CLV 1X2</h3>{kv_table(bet['clv_1x2'])}")
    style = ("body{font-family:system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#1a1a1a}"
             "table{border-collapse:collapse;margin:.5rem 0 1.5rem}th,td{border-bottom:1px solid #ddd;"
             "padding:.3rem .8rem;text-align:left;font-variant-numeric:tabular-nums}th{font-weight:500;color:#555}"
             ".verdict{padding:.8rem 1rem;background:#f4f4f0;border-left:4px solid #555}")
    path = out / "report.html"
    path.write_text(f"<!DOCTYPE html><html lang='fr'><meta charset='utf-8'><title>MWtrader backtest</title>"
                    f"<style>{style}</style><body>{''.join(sections)}</body></html>", encoding="utf-8")
    return path


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4f}" if abs(v) < 100 else f"{v:,.2f}"
    return str(v)


def write_summary(results: dict[str, dict], out_dir: str | Path) -> Path:
    """Tableau comparatif des modèles (Markdown + JSON)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    head = ("| Modèle | Log-loss modèle | Log-loss marché (clôture) | Écart | p (modèle meilleur) "
            "| ECE | Paris | ROI | IC 95 % ROI | CLV moyen | Capital final |")
    lines = [head, "|" + " --- |" * 11]
    for name, r in results.items():
        vs = r.get("vs_close", {})
        dm = vs.get("diebold_mariano", {})
        bet = r.get("betting", {})
        n = sum(m.get("n_bets", 0) for m in bet.get("by_market", {}).values())
        staked = sum(m.get("staked", 0) for m in bet.get("by_market", {}).values())
        profit = sum(m.get("profit", 0) for m in bet.get("by_market", {}).values())
        roi = profit / staked if staked else float("nan")
        ci = bet.get("by_market", {}).get("1x2", {})
        clv_v = bet.get("clv_1x2", {}).get("mean_log_clv", float("nan"))
        lines.append(
            f"| {name} | {r['model_1x2']['log_loss']:.4f} | {vs.get('log_loss_market', float('nan')):.4f} "
            f"| {dm.get('mean_diff', float('nan')):+.4f} | {dm.get('p_model_better', float('nan')):.3g} "
            f"| {r['model_1x2']['ece']:.4f} | {n} | {roi:+.1%} "
            f"| [{ci.get('ci_low', float('nan')):+.1%} ; {ci.get('ci_high', float('nan')):+.1%}] (1X2) "
            f"| {clv_v:+.3f} | {bet.get('final_bankroll', float('nan')):.0f} |")
    text = ("# Comparaison des modèles\n\nÉcart = log-loss modèle − log-loss marché ; négatif = le modèle "
            "fait mieux que le marché.\n\n" + "\n".join(lines) + "\n")

    # Écart par championnat et par modèle (trié du plus favorable au moins favorable)
    leagues = sorted({lg for r in results.values() for lg in r.get("by_league", {})})
    if leagues:
        names = list(results)
        first = results[names[-1]].get("by_league", {})
        leagues.sort(key=lambda lg: first.get(lg, {}).get("diff", 9))
        rows = ["| Championnat | Matchs | Marge bookmaker | " + " | ".join(f"Écart {n}" for n in names)
                + f" | p ({names[-1]} meilleur) |", "|" + " --- |" * (len(names) + 4)]
        for lg in leagues:
            ref = first.get(lg, {})
            cells = [f"{results[n].get('by_league', {}).get(lg, {}).get('diff', float('nan')):+.4f}" for n in names]
            rows.append(f"| {lg} | {ref.get('n', 0)} | {ref.get('overround', float('nan')):.1%} | "
                        + " | ".join(cells) + f" | {ref.get('p_model_better', float('nan')):.3g} |")
        text += "\n## Par championnat (modèle vs clôture)\n\n" + "\n".join(rows) + "\n"
    (out / "summary.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    path = out / "summary.md"
    path.write_text(text, encoding="utf-8")
    return path
