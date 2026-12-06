"""Critère de Kelly : issue seule et issues mutuellement exclusives (1X2)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def kelly_single(p: float, odds: float) -> float:
    """f* = (p*o - 1) / (o - 1), ramené à 0 si l'EV est négative."""
    if odds <= 1.0:
        return 0.0
    return max(0.0, (p * odds - 1.0) / (odds - 1.0))


def kelly_exclusive(probs: np.ndarray, odds: np.ndarray) -> np.ndarray:
    """Fractions optimales sur des issues mutuellement exclusives et exhaustives.

    Maximise E[log richesse] où, si l'issue j se réalise :
        richesse = 1 - somme(f) + f_j * o_j
    """
    probs = np.asarray(probs, dtype=float)
    odds = np.asarray(odds, dtype=float)
    ev = probs * odds - 1.0
    if np.all(ev <= 0):
        return np.zeros_like(probs)
    positive = ev > 0
    if positive.sum() == 1:
        f = np.zeros_like(probs)
        j = int(np.argmax(positive))
        f[j] = kelly_single(probs[j], odds[j])
        return f

    def neg_growth(f: np.ndarray) -> float:
        wealth = 1.0 - f.sum() + f * odds
        return -float(np.sum(probs * np.log(np.clip(wealth, 1e-12, None))))

    x0 = np.where(positive, 0.01, 0.0)
    bounds = [(0.0, 0.99) if pos else (0.0, 0.0) for pos in positive]
    cons = [{"type": "ineq", "fun": lambda f: 0.99 - f.sum()}]
    res = minimize(neg_growth, x0, method="SLSQP", bounds=bounds, constraints=cons)
    return np.clip(res.x, 0.0, None)
