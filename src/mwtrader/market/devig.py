"""Retrait de la marge du bookmaker (de-vig).

Trois méthodes :
- proportionnelle : p_i = pi_i / somme(pi)
- puissance       : p_i = pi_i ** k, k choisi pour que la somme fasse 1
- Shin (défaut)   : modèle à parieurs informés, z résolu numériquement

pi_i = 1 / cote_i est la probabilité implicite brute.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def implied(odds: np.ndarray) -> np.ndarray:
    odds = np.asarray(odds, dtype=float)
    if np.any(odds <= 1.0):
        raise ValueError("Toutes les cotes décimales doivent être > 1.")
    return 1.0 / odds


def overround(odds: np.ndarray) -> float:
    """Marge totale : somme(1/cote) - 1."""
    return float(implied(odds).sum() - 1.0)


def proportional(odds: np.ndarray) -> np.ndarray:
    pi = implied(odds)
    return pi / pi.sum()


def power(odds: np.ndarray) -> np.ndarray:
    pi = implied(odds)
    if abs(pi.sum() - 1.0) < 1e-12:
        return pi
    k = brentq(lambda k: np.sum(pi**k) - 1.0, 1e-6, 50.0)
    p = pi**k
    return p / p.sum()


def _shin_probs(pi: np.ndarray, z: float) -> np.ndarray:
    big_pi = pi.sum()
    return (np.sqrt(z**2 + 4.0 * (1.0 - z) * pi**2 / big_pi) - z) / (2.0 * (1.0 - z))


def shin(odds: np.ndarray) -> np.ndarray:
    pi = implied(odds)
    if pi.sum() <= 1.0 + 1e-12:
        # Pas de marge (ou marge négative) : rien à retirer.
        return pi / pi.sum()
    z = brentq(lambda z: _shin_probs(pi, z).sum() - 1.0, 0.0, 0.999)
    p = _shin_probs(pi, z)
    return p / p.sum()


METHODS = {"shin": shin, "proportional": proportional, "power": power}


def devig(odds: np.ndarray, method: str = "shin") -> np.ndarray:
    try:
        return METHODS[method](odds)
    except KeyError as exc:
        raise ValueError(f"Méthode inconnue : {method}. Choix : {list(METHODS)}") from exc


def devig_frame(odds_matrix: np.ndarray, method: str = "shin") -> np.ndarray:
    """Applique devig ligne par ligne ; NaN si une cote manque."""
    odds_matrix = np.asarray(odds_matrix, dtype=float)
    out = np.full_like(odds_matrix, np.nan)
    for i, row in enumerate(odds_matrix):
        if np.all(np.isfinite(row)) and np.all(row > 1.0):
            out[i] = devig(row, method)
    return out
