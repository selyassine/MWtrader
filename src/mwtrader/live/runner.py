"""Paper trading en direct de la stratégie déclarée (docs/decisions/0002).

À chaque exécution :
1. relève les cotes 1X2 (Pinnacle + bookmakers grand public) et les enregistre ;
2. place des paris VIRTUELS quand le meilleur bookmaker grand public paie plus que
   le prix Pinnacle sans marge (EV >= 2 %), via le Risk Engine et l'exécution papier ;
3. fixe la cote de clôture des paris dont le match a commencé (dernier relevé avant
   le coup d'envoi) et calcule le CLV ;
4. règle les paris terminés à partir des scores.

Aucun argent réel : seul PaperExecutionProvider est utilisé.
"""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from mwtrader.execution.base import Order
from mwtrader.execution.paper import PaperExecutionProvider
from mwtrader.live.odds_api import OddsApiClient, OddsApiError
from mwtrader.live.settle_fd import FD_CODES, fetch_results, match_result, season_code
from mwtrader.market.devig import shin
from mwtrader.risk.engine import Decision, MarketRequest, OutcomeQuote, PortfolioState, RiskEngine, RiskLimits

# 13 championnats, par ordre de priorité (ceux qui ont produit le plus de paris en backtest d'abord).
# Tous couverts par football-data.co.uk, ce qui permet un règlement gratuit des paris.
DEFAULT_SPORTS = [
    "soccer_england_league2", "soccer_spain_segunda_division", "soccer_efl_champ", "soccer_france_ligue_two",
    "soccer_england_league1", "soccer_greece_super_league", "soccer_italy_serie_b", "soccer_germany_bundesliga2",
    "soccer_portugal_primeira_liga", "soccer_turkey_super_league", "soccer_belgium_first_div",
    "soccer_netherlands_eredivisie", "soccer_spl",
]
CREDIT_RESERVE = 20          # crédits toujours gardés en réserve
CLOSE_MIN_CREDITS = 80       # en dessous, pas de relevé de clôture
SCORES_MIN_CREDITS = 150     # en dessous, pas de scores payants (règlement via football-data uniquement)
SHARP = "pinnacle"
# Liste blanche : bookmakers internationaux sans restriction de pays (à adapter à ce qui
# t'est réellement accessible). Surchargeable par la variable d'environnement MWTRADER_BOOKS.
DEFAULT_BOOKS = ("onexbet", "marathonbet", "betsson", "sport888", "coolbet", "betonlineag")
MAX_QUOTE_AGE = timedelta(minutes=60)  # une cote plus ancienne est jugée périmée
CLOSE_WINDOW = timedelta(minutes=75)   # mode « close » : matchs qui commencent bientôt
CLOSE_REFRESH = timedelta(minutes=40)  # pas de nouveau relevé si le dernier est plus récent
VOID_AFTER = timedelta(days=7)         # au-delà, un pari non réglé est annulé (match reporté)
INITIAL_BANKROLL = 1000.0
MIN_LEAD = timedelta(minutes=15)       # pas de pari à moins de 15 min du coup d'envoi
SETTLE_AFTER = timedelta(hours=2, minutes=30)

SNAP_COLS = ["captured_at", "sport", "event_id", "commence_time", "home", "away",
             "pin_h", "pin_d", "pin_a", "soft_h", "soft_d", "soft_a",
             "soft_book_h", "soft_book_d", "soft_book_a", "n_books"]
BET_COLS = ["bet_id", "placed_at", "sport", "event_id", "commence_time", "home", "away", "outcome",
            "book", "odds", "fair_prob", "ev", "stake", "status", "close_fair_prob", "close_captured_at",
            "clv", "profit", "settled_at"]


# ------------------------------------------------------------------ dates (toujours en UTC)
def _utc(values) -> pd.Series:
    return pd.to_datetime(values, utc=True, format="ISO8601")


def _utc1(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


# ------------------------------------------------------------------ parsing
def allowed_books() -> tuple[str, ...]:
    env = os.environ.get("MWTRADER_BOOKS", "").strip()
    return tuple(b.strip() for b in env.split(",") if b.strip()) if env else DEFAULT_BOOKS


def parse_event(ev: dict, sport: str, captured_at: str, books: tuple[str, ...] | None = None) -> dict:
    books = books or allowed_books()
    now = _utc1(captured_at)
    home, away = ev["home_team"], ev["away_team"]
    side = {home: "h", away: "a", "Draw": "d"}
    pin = {"h": np.nan, "d": np.nan, "a": np.nan}
    soft = {"h": (np.nan, ""), "d": (np.nan, ""), "a": (np.nan, "")}
    n_books = 0
    for bk in ev.get("bookmakers", []):
        key = bk["key"]
        if key != SHARP and key not in books:
            continue
        upd = bk.get("last_update")
        if upd and now - _utc1(upd) > MAX_QUOTE_AGE:
            continue  # cote périmée
        for mk in bk.get("markets", []):
            if mk["key"] != "h2h":
                continue
            prices = {side[o["name"]]: float(o["price"]) for o in mk["outcomes"] if o["name"] in side}
            if set(prices) != {"h", "d", "a"}:
                continue
            n_books += 1
            if key == SHARP:
                pin.update(prices)
            else:
                for s, p in prices.items():
                    if not np.isfinite(soft[s][0]) or p > soft[s][0]:
                        soft[s] = (p, key)
    return {"captured_at": captured_at, "sport": sport, "event_id": ev["id"],
            "commence_time": ev["commence_time"], "home": home, "away": away,
            "pin_h": pin["h"], "pin_d": pin["d"], "pin_a": pin["a"],
            "soft_h": soft["h"][0], "soft_d": soft["d"][0], "soft_a": soft["a"][0],
            "soft_book_h": soft["h"][1], "soft_book_d": soft["d"][1], "soft_book_a": soft["a"][1],
            "n_books": n_books}


def fair_probs(row: pd.Series | dict) -> np.ndarray | None:
    odds = np.array([row["pin_h"], row["pin_d"], row["pin_a"]], dtype=float)
    if not (np.isfinite(odds).all() and (odds > 1).all()):
        return None
    return shin(odds)


# ------------------------------------------------------------------ state
def _load(path: Path, cols: list[str]) -> pd.DataFrame:
    if path.exists() and path.stat().st_size > 0:
        text_cols = {"event_id", "bet_id", "status", "book", "placed_at", "close_captured_at", "settled_at",
                     "captured_at", "commence_time", "soft_book_h", "soft_book_d", "soft_book_a"}
        return pd.read_csv(path, dtype=dict.fromkeys(text_cols & set(cols), "object"))
    return pd.DataFrame(columns=cols)


def portfolio_state(bets: pd.DataFrame, now: datetime) -> PortfolioState:
    settled = bets[bets["status"].isin(["won", "lost", "void"])].copy()
    profit = pd.to_numeric(settled["profit"], errors="coerce").fillna(0)
    equity = INITIAL_BANKROLL + profit.sum()
    curve = INITIAL_BANKROLL + profit.cumsum()
    peak = max(INITIAL_BANKROLL, float(curve.max()) if len(curve) else INITIAL_BANKROLL)
    today = settled["settled_at"].astype(str).str[:10] == now.strftime("%Y-%m-%d")
    day_start = equity - profit[today.to_numpy()].sum()
    open_exp = pd.to_numeric(bets.loc[bets["status"] == "open", "stake"], errors="coerce").sum()
    return PortfolioState(bankroll=max(equity, 0.01), peak_bankroll=peak,
                          open_exposure=float(open_exp), day_start_bankroll=max(day_start, 0.01))


# ------------------------------------------------------------------ run
def last_credits(state: Path) -> int | None:
    """Crédits restants lors de la dernière exécution (None si inconnu)."""
    path = state / "runs.jsonl"
    if not path.exists():
        return None
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        value = json.loads(line).get("credits_remaining") if line.strip() else None
        if value not in (None, ""):
            try:
                return int(float(value))
            except ValueError:
                return None
    return None


def sports_to_close(bets: pd.DataFrame, snaps: pd.DataFrame, now: datetime) -> list[str]:
    """Championnats ayant un pari ouvert dont le match commence bientôt et sans relevé récent."""
    if bets.empty:
        return []
    ko = _utc(bets["commence_time"])
    soon = bets[(bets["status"] == "open") & (ko > _utc1(now)) & (ko <= _utc1(now + CLOSE_WINDOW))]
    out = []
    for sport, g in soon.groupby("sport"):
        recent = snaps[(snaps["sport"] == sport) & snaps["event_id"].isin(g["event_id"])]
        last = _utc(recent["captured_at"]).max() if len(recent) else None
        if last is None or pd.isna(last) or _utc1(now) - last > CLOSE_REFRESH:
            out.append(sport)
    return sorted(out)


def run(state_dir: str | Path, sports: list[str] | None = None, client: OddsApiClient | None = None,
        now: datetime | None = None, place_bets: bool = True, min_ev: float = 0.02,
        mode: str = "full", results_fetcher=fetch_results) -> dict:
    """mode « full » : tous les championnats ; mode « close » : seulement ceux qui ont
    un pari ouvert sur le point de commencer (relevé de clôture, économe en crédits)."""
    state = Path(state_dir)
    state.mkdir(parents=True, exist_ok=True)
    client = client or OddsApiClient()
    now = now or datetime.now(UTC)
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    sports = sports or DEFAULT_SPORTS
    log: dict = {"run_at": stamp, "mode": mode, "sports": {}, "errors": []}

    snaps = _load(state / "snapshots.csv", SNAP_COLS)
    bets = _load(state / "bets.csv", BET_COLS)
    credits = last_credits(state)
    log["credits_before"] = credits
    if mode == "close":
        sports = sports_to_close(bets, snaps, now)
        if credits is not None and credits < CLOSE_MIN_CREDITS:
            log["skipped"] = f"clôture ignorée : {credits} crédits restants"
            sports = []
    elif credits is not None and credits < len(sports) + CREDIT_RESERVE:
        keep = max(0, credits - CREDIT_RESERVE)
        log["skipped"] = f"budget : {keep}/{len(sports)} championnats relevés ({credits} crédits)"
        sports = sports[:keep]

    # 1. Relevé des cotes
    books = allowed_books()
    log["books"] = list(books)
    # Un pari ouvert chez un bookmaker sorti de la liste blanche ne compte pas : annulé
    off_list = (bets["status"] == "open") & ~bets["book"].isin(books)
    bets.loc[off_list, ["status", "profit", "settled_at"]] = ["void", 0.0, stamp]
    log["bets_voided_off_list"] = int(off_list.sum())
    new_rows = []
    for sport in sports:
        try:
            events = client.odds(sport)
        except OddsApiError as exc:
            log["errors"].append(str(exc))
            continue
        rows = [parse_event(ev, sport, stamp, books) for ev in events]
        new_rows += rows
        seen = sorted({bk["key"] for ev in events for bk in ev.get("bookmakers", [])})
        log["sports"][sport] = {"events": len(events), "with_pinnacle": int(sum(np.isfinite(r["pin_h"]) for r in rows)),
                                "bookmakers": seen}
    fresh = pd.DataFrame(new_rows, columns=SNAP_COLS)
    snaps = pd.concat([snaps, fresh], ignore_index=True) if len(snaps) else fresh

    # 2. Paris virtuels
    engine = RiskEngine(RiskLimits(min_ev=min_ev))
    broker = PaperExecutionProvider()
    placed = 0
    if place_bets:
        already = set(bets["event_id"].astype(str))
        for _, row in fresh.iterrows():
            kickoff = _utc1(row["commence_time"]).to_pydatetime()
            if row["event_id"] in already or kickoff - now < MIN_LEAD:
                continue
            p = fair_probs(row)
            soft = np.array([row["soft_h"], row["soft_d"], row["soft_a"]], dtype=float)
            if p is None or not (np.isfinite(soft).all() and (soft > 1).all()):
                continue
            req = MarketRequest(
                event_id=row["event_id"], market="1x2",
                quotes=[OutcomeQuote(outcome=o, probability=float(pi), odds=float(od))
                        for o, pi, od in zip("HDA", p, soft, strict=True)],
                odds_age_minutes=0, model_validated=True, inputs_complete=True)
            for dec, o, pi, od in zip(engine.evaluate(req, portfolio_state(bets, now)), "HDA", p, soft, strict=True):
                if dec.decision is not Decision.APPROVE:
                    continue
                fill = broker.place(Order(event_id=row["event_id"], market="1x2", outcome=o, stake=dec.stake,
                                          odds=float(od), placed_at=now))
                if fill.status != "filled":
                    continue
                bet = {"bet_id": f"{row['event_id']}-{o}", "placed_at": stamp, "sport": row["sport"],
                       "event_id": row["event_id"], "commence_time": row["commence_time"],
                       "home": row["home"], "away": row["away"], "outcome": o,
                       "book": row[f"soft_book_{o.lower()}"], "odds": float(od), "fair_prob": float(pi),
                       "ev": dec.expected_value, "stake": dec.stake, "status": "open"}
                bets = pd.concat([bets, pd.DataFrame([bet])], ignore_index=True)
                placed += 1
    log["bets_placed"] = placed

    # 3. Cote de clôture (dernier relevé Pinnacle avant le coup d'envoi)
    for i, b in bets.iterrows():
        if pd.notna(b.get("close_fair_prob")) or _utc1(b["commence_time"]) > _utc1(now):
            continue
        ev = snaps[(snaps["event_id"].astype(str) == str(b["event_id"]))
                   & (_utc(snaps["captured_at"]) < _utc(b["commence_time"]))
                   & snaps["pin_h"].notna()]
        if ev.empty:
            continue
        last = ev.sort_values("captured_at").iloc[-1]
        p = fair_probs(last)
        if p is None:
            continue
        pc = float(p["HDA".index(b["outcome"])])
        bets.loc[i, ["close_fair_prob", "close_captured_at", "clv"]] = [pc, last["captured_at"],
                                                                       float(np.log(b["odds"] * pc))]

    # 4. Règlement : d'abord football-data (gratuit), puis scores The Odds API si le budget le permet
    due = bets[(bets["status"] == "open")
               & (_utc(bets["commence_time"]) < _utc1(now - SETTLE_AFTER))]
    settled = 0

    def settle(i: int, b: pd.Series, hg: int, ag: int, source: str) -> None:
        result = "H" if hg > ag else "D" if hg == ag else "A"
        won = result == b["outcome"]
        bets.loc[i, ["status", "profit", "settled_at"]] = [
            "won" if won else "lost", float(b["stake"] * (b["odds"] - 1) if won else -b["stake"]), stamp]
        log.setdefault("settled_by", {}).setdefault(source, 0)
        log["settled_by"][source] += 1

    cache: dict[tuple[str, str], pd.DataFrame | None] = {}
    for i, b in due.iterrows():
        code = FD_CODES.get(b["sport"])
        if not code:
            continue
        kickoff = _utc1(b["commence_time"])
        key = (code, season_code(kickoff))
        if key not in cache:
            try:
                cache[key] = results_fetcher(*key)
            except Exception as exc:  # réseau, fichier absent
                log["errors"].append(f"football-data {key}: {exc}")
                cache[key] = None
        if cache[key] is None:
            continue
        score = match_result(cache[key], b["home"], b["away"], kickoff)
        if score:
            settle(i, b, *score, "football-data")
            settled += 1

    due = bets[(bets["status"] == "open") & (_utc(bets["commence_time"]) < _utc1(now - SETTLE_AFTER))]
    budget_ok = credits is None or credits >= SCORES_MIN_CREDITS
    for sport in sorted(due["sport"].unique()) if budget_ok else []:
        try:
            scores = {s["id"]: s for s in client.scores(sport) if s.get("completed")}
        except OddsApiError as exc:
            log["errors"].append(str(exc))
            continue
        for i, b in due[due["sport"] == sport].iterrows():
            s = scores.get(str(b["event_id"]))
            if not s or not s.get("scores"):
                continue
            goals = {x["name"]: int(x["score"]) for x in s["scores"]}
            hg, ag = goals.get(b["home"]), goals.get(b["away"])
            if hg is None or ag is None:
                continue
            settle(i, b, hg, ag, "odds-api")
            settled += 1
    # Pari toujours ouvert longtemps après le match (reporté, annulé, score introuvable) : annulé
    stale = (bets["status"] == "open") & (_utc(bets["commence_time"]) < _utc1(now - VOID_AFTER))
    bets.loc[stale, ["status", "profit", "settled_at"]] = ["void", 0.0, stamp]
    log["bets_settled"] = settled
    log["bets_voided"] = int(stale.sum())
    log["credits_remaining"], log["credits_used"] = client.remaining, client.used

    snaps[SNAP_COLS].to_csv(state / "snapshots.csv", index=False)
    bets.reindex(columns=BET_COLS).to_csv(state / "bets.csv", index=False)
    with (state / "runs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(log, default=str) + "\n")
    (state / "summary.md").write_text(summary(bets, log, now), encoding="utf-8")
    return log


def summary(bets: pd.DataFrame, log: dict, now: datetime) -> str:
    st = portfolio_state(bets, now)
    done = bets[bets["status"].isin(["won", "lost"])]
    staked = pd.to_numeric(done["stake"], errors="coerce").sum()
    profit = pd.to_numeric(done["profit"], errors="coerce").sum()
    clv = pd.to_numeric(bets.loc[bets["status"] != "void", "clv"], errors="coerce").dropna()
    if len(clv) > 1:
        se = clv.std(ddof=1) / np.sqrt(len(clv))
        clv_txt = f"{clv.mean():+.2%} (IC 95 % [{clv.mean() - 1.96 * se:+.2%} ; {clv.mean() + 1.96 * se:+.2%}])"
    else:
        clv_txt = "pas encore assez de paris clôturés"
    lines = [
        "# MWtrader — paper trading en direct",
        "",
        f"Dernière exécution : {log['run_at']} · crédits API restants : "
        f"{log.get('credits_remaining') or log.get('credits_before')}",
        "",
        "| Indicateur | Valeur |",
        "| --- | --- |",
        f"| Capital virtuel | {st.bankroll:.2f} (départ {INITIAL_BANKROLL:.0f}) |",
        f"| Paris placés | {len(bets)} (ouverts : {int((bets['status'] == 'open').sum())}) |",
        f"| Paris réglés | {len(done)} · ROI {profit / staked:+.2%} |" if staked else "| Paris réglés | 0 |",
        f"| CLV moyen (critère principal) | {clv_txt} |",
        f"| Paris avec CLV > 0 | {(clv > 0).mean():.0%} sur {len(clv)} |" if len(clv) else "| Paris avec CLV > 0 | — |",
        "",
        "## Dernier relevé",
        "",
        "| Championnat | Matchs | Avec Pinnacle | Bookmakers |",
        "| --- | --- | --- | --- |",
    ]
    for sport, s in log["sports"].items():
        lines.append(f"| {sport} | {s['events']} | {s['with_pinnacle']} | {len(s['bookmakers'])} |")
    if log["errors"]:
        lines += ["", "## Erreurs", ""] + [f"- {e}" for e in log["errors"]]
    return "\n".join(lines) + "\n"
