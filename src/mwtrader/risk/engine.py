"""Risk Engine déterministe.

Seul module autorisé à valider une mise. Même état + mêmes règles = même décision.
Aucun agent ni LLM ne peut modifier les limites pendant l'exécution (modèles figés).
"""
from __future__ import annotations

from enum import StrEnum

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from mwtrader.risk.kelly import kelly_exclusive


class Decision(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"


class RiskLimits(BaseModel):
    model_config = ConfigDict(frozen=True)

    kelly_fraction: float = Field(0.25, gt=0, le=1)
    max_stake_pct: float = Field(0.01, gt=0, le=0.05)
    max_event_exposure_pct: float = Field(0.02, gt=0, le=0.10)
    max_open_exposure_pct: float = Field(0.10, gt=0, le=0.50)
    max_daily_loss_pct: float = Field(0.03, gt=0, le=0.20)
    max_drawdown_pct: float = Field(0.20, gt=0, le=0.50)
    max_odds: float = Field(5.0, gt=1)
    min_ev: float = Field(0.03, ge=0)
    max_ev: float = Field(0.15, gt=0)            # au-delà : cote probablement erronée ou périmée
    min_stake: float = Field(1.0, ge=0)          # en unités monétaires
    max_model_divergence: float = Field(0.08, ge=0)


class PortfolioState(BaseModel):
    model_config = ConfigDict(frozen=True)

    bankroll: float = Field(gt=0)
    peak_bankroll: float = Field(gt=0)
    open_exposure: float = Field(0, ge=0)
    day_start_bankroll: float = Field(gt=0)


class OutcomeQuote(BaseModel):
    model_config = ConfigDict(frozen=True)

    outcome: str
    probability: float = Field(ge=0, le=1)
    odds: float = Field(gt=1)
    reference_probability: float | None = Field(None, ge=0, le=1)  # 2e modèle, pour la divergence


class MarketRequest(BaseModel):
    """Un marché complet (ex. les 3 issues d'un 1X2), issues mutuellement exclusives."""
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    event_id: str
    market: str
    quotes: list[OutcomeQuote]
    odds_age_minutes: float = Field(ge=0)
    model_validated: bool
    inputs_complete: bool


class StakeDecision(BaseModel):
    outcome: str
    decision: Decision
    stake: float
    expected_value: float
    reasons: list[str]


class RiskEngine:
    def __init__(self, limits: RiskLimits | None = None, max_odds_age_minutes: float = 30.0):
        self.limits = limits or RiskLimits()
        self.max_odds_age_minutes = max_odds_age_minutes

    def evaluate(self, req: MarketRequest, state: PortfolioState) -> list[StakeDecision]:
        L = self.limits
        global_reasons: list[str] = []
        if req.odds_age_minutes > self.max_odds_age_minutes:
            global_reasons.append("cote_obsolete")
        if not req.model_validated:
            global_reasons.append("modele_non_valide")
        if not req.inputs_complete:
            global_reasons.append("donnees_incompletes")
        if state.bankroll <= state.peak_bankroll * (1 - L.max_drawdown_pct):
            global_reasons.append("arret_drawdown")
        if state.bankroll <= state.day_start_bankroll * (1 - L.max_daily_loss_pct):
            global_reasons.append("perte_journaliere_max")

        probs = np.array([q.probability for q in req.quotes])
        odds = np.array([q.odds for q in req.quotes])
        evs = probs * odds - 1.0

        # Exclusion issue par issue avant le calcul de Kelly
        eligible = np.ones(len(req.quotes), dtype=bool)
        per_reasons: list[list[str]] = [[] for _ in req.quotes]
        for i, q in enumerate(req.quotes):
            if evs[i] < L.min_ev:
                per_reasons[i].append("ev_insuffisante")
            if evs[i] > L.max_ev:
                per_reasons[i].append("ev_suspecte")
            if q.odds > L.max_odds:
                per_reasons[i].append("cote_trop_haute")
            if (q.reference_probability is not None
                    and abs(q.probability - q.reference_probability) > L.max_model_divergence):
                per_reasons[i].append("divergence_modeles")
            if per_reasons[i]:
                eligible[i] = False

        fractions = np.zeros(len(req.quotes))
        if not global_reasons and eligible.any():
            masked_odds = np.where(eligible, odds, 1.0 + 1e-9)
            fractions = kelly_exclusive(probs, masked_odds) * eligible * L.kelly_fraction

        stakes = np.minimum(fractions, L.max_stake_pct) * state.bankroll
        # Plafond d'exposition par événement
        event_cap = L.max_event_exposure_pct * state.bankroll
        if stakes.sum() > event_cap:
            stakes *= event_cap / stakes.sum()
        # Plafond d'exposition ouverte totale
        room = max(0.0, L.max_open_exposure_pct * state.bankroll - state.open_exposure)
        if stakes.sum() > room:
            stakes *= room / stakes.sum() if stakes.sum() > 0 else 0.0
        stakes = np.floor(stakes * 100) / 100  # arrondi au centime inférieur

        out: list[StakeDecision] = []
        for i, q in enumerate(req.quotes):
            reasons = global_reasons + per_reasons[i]
            stake = float(stakes[i])
            if not reasons and stake < L.min_stake:
                reasons = ["mise_sous_minimum" if room > 0 else "exposition_max"]
            approved = not reasons
            out.append(StakeDecision(
                outcome=q.outcome,
                decision=Decision.APPROVE if approved else Decision.REJECT,
                stake=stake if approved else 0.0,
                expected_value=float(evs[i]),
                reasons=reasons,
            ))
        return out
