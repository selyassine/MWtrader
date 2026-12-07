"""Tableau de bord HTML autonome (aucune dépendance externe), généré à chaque exécution.

Publié avec GitHub Pages depuis la branche `paper` : consultable sur ordinateur et téléphone,
installable sur l'écran d'accueil (manifest PWA).
"""
from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from mwtrader.live.runner import BET_COLS, INITIAL_BANKROLL, SNAP_COLS, _load, portfolio_state

OUTCOME = {"H": "Domicile", "D": "Nul", "A": "Extérieur"}
STATUS = {"open": "Ouvert", "won": "Gagné", "lost": "Perdu", "void": "Annulé"}
LEAGUE = {
    "soccer_england_league2": "League Two (ANG)",
    "soccer_spain_segunda_division": "Segunda División (ESP)",
    "soccer_france_ligue_two": "Ligue 2 (FRA)",
}


def _e(x) -> str:
    return html.escape(str(x))


def _fmt_dt(value) -> str:
    try:
        return pd.Timestamp(value).tz_convert("Africa/Tunis").strftime("%d/%m %H:%M")
    except (TypeError, ValueError):
        return "—"


def _line_chart(xs: list[str], ys: list[float], ref: float | None, label: str, pct: bool = False) -> str:
    """Courbe SVG simple, axes minimaux, ligne de référence optionnelle."""
    if len(ys) < 2:
        return f"<p class='empty'>{_e(label)} : pas encore assez de points.</p>"
    w, h, pl, pr, pt, pb = 640, 220, 56, 12, 12, 28
    lo, hi = min(ys + ([ref] if ref is not None else [])), max(ys + ([ref] if ref is not None else []))
    if hi == lo:
        hi, lo = hi + 1, lo - 1
    pad = (hi - lo) * 0.08
    lo, hi = lo - pad, hi + pad

    def sx(i: int) -> float:
        return pl + i * (w - pl - pr) / (len(ys) - 1)

    def sy(v: float) -> float:
        return pt + (hi - v) * (h - pt - pb) / (hi - lo)

    pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(ys))
    fmt = (lambda v: f"{v:+.1%}") if pct else (lambda v: f"{v:,.0f}".replace(",", " "))
    ticks = "".join(
        f"<line x1='{pl}' x2='{w - pr}' y1='{sy(t):.1f}' y2='{sy(t):.1f}' class='grid'/>"
        f"<text x='{pl - 6}' y='{sy(t) + 4:.1f}' class='tick' text-anchor='end'>{fmt(t)}</text>"
        for t in np.linspace(lo + pad, hi - pad, 4))
    ref_line = (f"<line x1='{pl}' x2='{w - pr}' y1='{sy(ref):.1f}' y2='{sy(ref):.1f}' class='ref'/>"
                if ref is not None else "")
    last = ys[-1]
    return (f"<svg viewBox='0 0 {w} {h}' role='img' aria-label='{_e(label)}'>{ticks}{ref_line}"
            f"<polyline points='{pts}' class='line'/>"
            f"<circle cx='{sx(len(ys) - 1):.1f}' cy='{sy(last):.1f}' r='3.5' class='dot'/>"
            f"<text x='{pl}' y='{h - 8}' class='tick'>{_e(xs[0])}</text>"
            f"<text x='{w - pr}' y='{h - 8}' class='tick' text-anchor='end'>{_e(xs[-1])}</text></svg>")


def opportunity_lifetime(bets: pd.DataFrame, snaps: pd.DataFrame) -> dict:
    """Durée de vie des opportunités : la cote jouée (ou mieux) est-elle encore proposée
    par un bookmaker de la liste blanche aux relevés suivants, avant le coup d'envoi ?"""
    out = {"followed": 0, "still_next": None, "still_kickoff": None, "median_gone_h": None}
    if bets.empty or snaps.empty:
        return out
    snaps = snaps.assign(_t=pd.to_datetime(snaps["captured_at"], utc=True, format="ISO8601"))
    next_ok, kick_ok, gone_after = [], [], []
    for b in bets.itertuples():
        placed = pd.to_datetime(b.placed_at, utc=True, format="ISO8601")
        kick = pd.to_datetime(b.commence_time, utc=True, format="ISO8601")
        later = snaps[(snaps["event_id"].astype(str) == str(b.event_id)) & (snaps["_t"] > placed)
                      & (snaps["_t"] < kick)].sort_values("_t")
        if later.empty:
            continue
        avail = (pd.to_numeric(later[f"soft_{b.outcome.lower()}"], errors="coerce") >= b.odds - 1e-9).to_numpy()
        next_ok.append(bool(avail[0]))
        kick_ok.append(bool(avail[-1]))
        if not avail.all():
            first_gone = later["_t"].iloc[int(np.argmin(avail))]
            gone_after.append((first_gone - placed).total_seconds() / 3600)
    if next_ok:
        out.update(followed=len(next_ok), still_next=float(np.mean(next_ok)), still_kickoff=float(np.mean(kick_ok)),
                   median_gone_h=float(np.median(gone_after)) if gone_after else None)
    return out


def build(state_dir: str | Path, out: str | Path | None = None) -> Path:
    state = Path(state_dir)
    bets = _load(state / "bets.csv", BET_COLS)
    snaps = _load(state / "snapshots.csv", SNAP_COLS)
    runs = []
    if (state / "runs.jsonl").exists():
        runs = [json.loads(line) for line in (state / "runs.jsonl").read_text(encoding="utf-8").splitlines() if line]
    last_run = runs[-1] if runs else {}
    last_full = next((r for r in reversed(runs) if r.get("mode", "full") == "full"), {})
    now = datetime.now().astimezone()
    st = portfolio_state(bets, now)

    for c in ("odds", "fair_prob", "ev", "stake", "profit", "clv", "close_fair_prob"):
        bets[c] = pd.to_numeric(bets[c], errors="coerce")
    valid = bets[bets["status"] != "void"]
    done = valid[valid["status"].isin(["won", "lost"])].sort_values("settled_at")
    open_bets = valid[valid["status"] == "open"].sort_values("commence_time")
    clv = valid["clv"].dropna()

    staked, profit = done["stake"].sum(), done["profit"].sum()
    roi = profit / staked if staked else float("nan")
    if len(clv) > 1:
        se = clv.std(ddof=1) / np.sqrt(len(clv))
        clv_main, clv_sub = f"{clv.mean():+.2%}", f"IC 95 % [{clv.mean() - 1.96 * se:+.2%} ; {clv.mean() + 1.96 * se:+.2%}]"
        clv_ok = "pos" if clv.mean() - 1.96 * se > 0 else "neg" if clv.mean() + 1.96 * se < 0 else ""
    else:
        clv_main, clv_sub, clv_ok = "—", "en attente de paris clôturés", ""
    target = 300
    progress = min(1.0, len(clv) / target)

    # Courbes
    eq_x = ["départ"] + [_fmt_dt(t) for t in done["settled_at"]]
    eq_y = [INITIAL_BANKROLL, *list(INITIAL_BANKROLL + done["profit"].cumsum())]
    cl = valid.dropna(subset=["clv"]).sort_values("commence_time")
    clv_x = [_fmt_dt(t) for t in cl["commence_time"]]
    clv_y = list(cl["clv"].expanding().mean())

    def kpi(title: str, value: str, sub: str = "", cls: str = "") -> str:
        return (f"<div class='kpi {cls}'><div class='kpi-t'>{_e(title)}</div><div class='kpi-v'>{_e(value)}</div>"
                f"<div class='kpi-s'>{_e(sub)}</div></div>")

    kpis = "".join([
        kpi("Capital virtuel", f"{st.bankroll:,.2f}".replace(",", " "), f"départ {INITIAL_BANKROLL:,.0f}".replace(",", " ")),
        kpi("CLV moyen", clv_main, clv_sub, clv_ok),
        kpi("Paris clôturés", f"{len(clv)}", f"objectif {target} pour conclure"),
        kpi("ROI réglé", f"{roi:+.1%}" if staked else "—", f"{len(done)} paris réglés · indicatif"),
        kpi("Exposition ouverte", f"{st.open_exposure:,.2f}".replace(",", " "), f"{len(open_bets)} pari{'s' if len(open_bets) > 1 else ''} ouvert{'s' if len(open_bets) > 1 else ''}"),
    ])

    def bet_rows(df: pd.DataFrame, settled: bool) -> str:
        if df.empty:
            return "<tr><td colspan='9' class='empty'>Aucun pari.</td></tr>"
        rows = []
        for b in df.itertuples():
            res = (f"<span class='st st-{b.status}'>{STATUS.get(b.status, b.status)}</span>")
            last = (f"{b.profit:+.2f}" if settled and pd.notna(b.profit) else
                    (f"{b.clv:+.1%}" if pd.notna(b.clv) else "—"))
            rows.append(
                f"<tr><td>{_fmt_dt(b.commence_time)}</td><td class='match'>{_e(b.home)} – {_e(b.away)}"
                f"<div class='small'>{_e(LEAGUE.get(b.sport, b.sport))}</div></td>"
                f"<td>{OUTCOME.get(b.outcome, b.outcome)}</td><td>{_e(b.book)}</td>"
                f"<td class='num'>{b.odds:.2f}</td><td class='num'>{b.ev:+.1%}</td>"
                f"<td class='num'>{b.stake:.2f}</td><td class='num'>{last}</td><td>{res}</td></tr>")
        return "".join(rows)

    def breakdown(col: str, names: dict | None = None) -> str:
        if valid.empty:
            return "<tr><td colspan='4' class='empty'>—</td></tr>"
        g = valid.groupby(col).agg(n=("stake", "size"), clv=("clv", "mean"), staked=("stake", "sum"))
        prof = done.groupby(col)["profit"].sum()
        rows = []
        for k, r in g.sort_values("n", ascending=False).iterrows():
            name = (names or {}).get(k, k)
            rows.append(f"<tr><td>{_e(name)}</td><td class='num'>{int(r.n)}</td>"
                        f"<td class='num'>{'—' if pd.isna(r.clv) else f'{r.clv:+.1%}'}</td>"
                        f"<td class='num'>{prof.get(k, 0):+.2f}</td></tr>")
        return "".join(rows)

    life = opportunity_lifetime(valid, snaps)
    if life["followed"]:
        gone = "—" if life["median_gone_h"] is None else f"{life['median_gone_h']:.1f} h"
        life_html = (f"<table><tbody><tr><td>Paris suivis après le pari</td><td class='num'>{life['followed']}</td></tr>"
                     f"<tr><td>Cote encore disponible au relevé suivant</td><td class='num'>{life['still_next']:.0%}</td></tr>"
                     f"<tr><td>Cote encore disponible au dernier relevé avant le match</td><td class='num'>{life['still_kickoff']:.0%}</td></tr>"
                     f"<tr><td>Délai médian avant disparition (quand elle disparaît)</td><td class='num'>{gone}</td></tr></tbody></table>")
    else:
        life_html = "<p class='empty'>Pas encore de relevé après un pari.</p>"
    errors = "".join(f"<li>{_e(e)}</li>" for e in last_run.get("errors", []))
    leagues = "".join(f"<tr><td>{_e(LEAGUE.get(k, k))}</td><td class='num'>{v['events']}</td>"
                      f"<td class='num'>{v['with_pinnacle']}</td></tr>" for k, v in last_full.get("sports", {}).items())

    page = f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#0f172a">
<link rel="manifest" href="manifest.json">
<meta name="apple-mobile-web-app-capable" content="yes">
<title>MWtrader — paper trading</title>
<style>
:root{{--bg:#f7f7f5;--card:#fff;--ink:#1c1c1a;--mute:#6b6b66;--line:#e4e3de;--acc:#2f5d8a;--pos:#2e7d4f;--neg:#b3392f}}
@media (prefers-color-scheme:dark){{:root{{--bg:#121417;--card:#1b1e22;--ink:#ececea;--mute:#9a9a95;--line:#2c3036;--acc:#7aa7d6;--pos:#5fb383;--neg:#e0746a}}}}
*{{box-sizing:border-box}}body{{margin:0;font:15px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}}
main{{max-width:1100px;margin:0 auto;padding:20px 16px 48px}}
header{{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:16px}}
h1{{font-size:22px;margin:0}}h2{{font-size:16px;margin:28px 0 10px}}.small,.kpi-s,.tick{{color:var(--mute);font-size:12px}}
.banner{{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--acc);padding:10px 14px;border-radius:8px;margin-bottom:16px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}}
.kpi{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}}
.kpi-t{{color:var(--mute);font-size:12px;text-transform:uppercase;letter-spacing:.04em}}.kpi-v{{font-size:24px;font-weight:600;font-variant-numeric:tabular-nums;margin:2px 0}}
.kpi.pos .kpi-v{{color:var(--pos)}}.kpi.neg .kpi-v{{color:var(--neg)}}
.progress{{height:8px;background:var(--line);border-radius:4px;overflow:hidden;margin-top:6px}}.progress>div{{height:100%;background:var(--acc)}}
.charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;overflow-x:auto}}
svg{{width:100%;height:auto}}.line{{fill:none;stroke:var(--acc);stroke-width:2}}.dot{{fill:var(--acc)}}.grid{{stroke:var(--line)}}.ref{{stroke:var(--mute);stroke-dasharray:4 4}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}th,td{{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);white-space:nowrap}}
th{{color:var(--mute);font-weight:500;font-size:12px}}td.num,th.num{{text-align:right}}td.match{{white-space:normal;min-width:180px}}
.st{{font-size:12px;padding:2px 8px;border-radius:10px;background:var(--line)}}.st-won{{color:var(--pos)}}.st-lost{{color:var(--neg)}}
.empty{{color:var(--mute);text-align:center}}.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px}}
ul.err{{color:var(--neg);margin:6px 0 0 18px;padding:0}}footer{{margin-top:32px;color:var(--mute);font-size:12px}}
</style></head><body><main>
<header><h1>MWtrader — paper trading</h1>
<div class="small">Mis à jour {_fmt_dt(last_run.get('run_at'))} (heure de Tunis) · crédits API : {_e(last_run.get('credits_remaining', '—'))}</div></header>
<div class="banner">Paris <strong>virtuels</strong> uniquement. Stratégie : prix Pinnacle sans marge contre les bookmakers de la liste blanche (EV ≥ 2 %). Le chiffre qui compte est le <strong>CLV</strong> ; le ROI reste dominé par le hasard sur quelques centaines de paris.
<div class="progress" title="{len(clv)} / {target} paris clôturés"><div style="width:{progress:.0%}"></div></div>
<div class="small">{len(clv)} / {target} paris clôturés avant de conclure</div>{f"<ul class='err'>{errors}</ul>" if errors else ""}</div>
<section class="kpis">{kpis}</section>
<h2>Évolution</h2>
<section class="charts">
<div class="card"><div class="small">Capital virtuel après chaque pari réglé</div>{_line_chart(eq_x, eq_y, INITIAL_BANKROLL, "Capital virtuel")}</div>
<div class="card"><div class="small">CLV moyen cumulé (au-dessus de 0 = on bat la clôture)</div>{_line_chart(clv_x, clv_y, 0.0, "CLV moyen cumulé", pct=True)}</div>
</section>
<h2>Disponibilité des opportunités</h2>
<div class="card"><div class="small">Un humain aurait-il le temps de jouer ? (mesure à la précision des relevés)</div>{life_html}</div>
<h2>Paris ouverts</h2>
<div class="card"><table><thead><tr><th>Coup d'envoi</th><th>Match</th><th>Pari</th><th>Bookmaker</th><th class="num">Cote</th><th class="num">EV</th><th class="num">Mise</th><th class="num">CLV</th><th>Statut</th></tr></thead>
<tbody>{bet_rows(open_bets, False)}</tbody></table></div>
<h2>Paris réglés <span class="small">(20 derniers ; liste complète dans bets.csv)</span></h2>
<div class="card"><table><thead><tr><th>Coup d'envoi</th><th>Match</th><th>Pari</th><th>Bookmaker</th><th class="num">Cote</th><th class="num">EV</th><th class="num">Mise</th><th class="num">Gain</th><th>Statut</th></tr></thead>
<tbody>{bet_rows(done.sort_values("commence_time", ascending=False).head(20), True)}</tbody></table></div>
<h2>Détail</h2>
<section class="two">
<div class="card"><table><thead><tr><th>Championnat</th><th class="num">Paris</th><th class="num">CLV</th><th class="num">Gain</th></tr></thead><tbody>{breakdown("sport", LEAGUE)}</tbody></table></div>
<div class="card"><table><thead><tr><th>Bookmaker</th><th class="num">Paris</th><th class="num">CLV</th><th class="num">Gain</th></tr></thead><tbody>{breakdown("book")}</tbody></table></div>
<div class="card"><div class="small">Dernier relevé complet</div><table><thead><tr><th>Championnat</th><th class="num">Matchs</th><th class="num">Avec Pinnacle</th></tr></thead><tbody>{leagues or "<tr><td colspan='3' class='empty'>—</td></tr>"}</tbody></table></div>
</section>
<footer>MWtrader · données The Odds API · aucune mise réelle.</footer>
</main></body></html>"""
    out_dir = Path(out) if out else state
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps({
        "name": "MWtrader", "short_name": "MWtrader", "start_url": ".", "display": "standalone",
        "background_color": "#0f172a", "theme_color": "#0f172a"}, ensure_ascii=False), encoding="utf-8")
    path = out_dir / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


__all__ = ["build"]
