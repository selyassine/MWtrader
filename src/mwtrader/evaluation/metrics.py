"""Métriques d'évaluation : qualité des probabilités et du rendement."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def log_loss_rows(probs: np.ndarray, outcome_idx: np.ndarray) -> np.ndarray:
    """Log-loss par match (multiclasse). probs : (n, k), outcome_idx : (n,)."""
    p = np.clip(probs[np.arange(len(outcome_idx)), outcome_idx], 1e-15, 1.0)
    return -np.log(p)


def brier_rows(probs: np.ndarray, outcome_idx: np.ndarray) -> np.ndarray:
    """Score de Brier multiclasse par match (somme sur les issues)."""
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(outcome_idx)), outcome_idx] = 1.0
    return np.sum((probs - onehot) ** 2, axis=1)


def ece(probs: np.ndarray, outcome_idx: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error, toutes issues confondues."""
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(outcome_idx)), outcome_idx] = 1.0
    p, y = probs.ravel(), onehot.ravel()
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def reliability_table(probs: np.ndarray, outcome_idx: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(outcome_idx)), outcome_idx] = 1.0
    p, y = probs.ravel(), onehot.ravel()
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    df = pd.DataFrame({"bin": bins, "p": p, "y": y})
    return df.groupby("bin").agg(n=("p", "size"), predicted=("p", "mean"), observed=("y", "mean")).reset_index()


def diebold_mariano(loss_model: np.ndarray, loss_ref: np.ndarray) -> dict[str, float]:
    """Test apparié : H0 = pertes égales. d < 0 => le modèle fait mieux que la référence.

    Matchs supposés indépendants (pas de correction HAC).
    """
    d = np.asarray(loss_model) - np.asarray(loss_ref)
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    stat = d.mean() / se if se > 0 else 0.0
    return {"mean_diff": float(d.mean()), "stat": float(stat),
            "p_two_sided": float(2 * norm.sf(abs(stat))),
            "p_model_better": float(norm.cdf(stat)), "n": n}


def block_bootstrap_roi(stakes: np.ndarray, profits: np.ndarray, blocks: np.ndarray,
                        n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """ROI et IC 95 % par bootstrap en blocs (bloc = journée)."""
    stakes, profits, blocks = map(np.asarray, (stakes, profits, blocks))
    if stakes.sum() == 0:
        return {"roi": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_bets": 0}
    uniq, inv = np.unique(blocks, return_inverse=True)
    s_b = np.bincount(inv, weights=stakes)
    p_b = np.bincount(inv, weights=profits)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    s_sum = s_b[draws].sum(axis=1)
    rois = np.divide(p_b[draws].sum(axis=1), s_sum, out=np.full(n_boot, np.nan), where=s_sum > 0)
    lo, hi = np.nanpercentile(rois, [2.5, 97.5])
    return {"roi": float(profits.sum() / stakes.sum()), "ci_low": float(lo), "ci_high": float(hi),
            "n_bets": int((stakes > 0).sum())}


def max_drawdown(equity: np.ndarray) -> float:
    equity = np.asarray(equity, dtype=float)
    if equity.size == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    return float(np.max((peak - equity) / peak))


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, float | bool]]:
    """Correction de Holm pour plusieurs stratégies testées."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out, still = {}, True
    running = 0.0
    for i, (name, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        still = still and adj <= alpha
        out[name] = {"p": p, "p_adjusted": adj, "reject_h0": still}
    return out


def required_bets(edge: float, sd_per_bet: float = 1.0, z: float = 1.96) -> int:
    """Nombre de paris pour qu'un avantage `edge` soit significatif : (z * sd / edge)^2."""
    return int(np.ceil((z * sd_per_bet / edge) ** 2))
