"""Valeur espérée et CLV."""
from __future__ import annotations

import numpy as np


def expected_value(prob: np.ndarray | float, odds: np.ndarray | float) -> np.ndarray | float:
    """EV par unité misée : p * o - 1."""
    return np.asarray(prob) * np.asarray(odds) - 1.0


def clv(odds_taken: np.ndarray | float, fair_close_prob: np.ndarray | float) -> np.ndarray | float:
    """Closing Line Value en log : log(cote prise / cote équitable de clôture).

    Positif = la cote obtenue était meilleure que le prix équitable final du marché.
    """
    fair_close_odds = 1.0 / np.asarray(fair_close_prob, dtype=float)
    return np.log(np.asarray(odds_taken, dtype=float) / fair_close_odds)
