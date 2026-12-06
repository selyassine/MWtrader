"""Modèle de Dixon-Coles (1997) pondéré dans le temps.

Buts domicile ~ Poisson(lambda), buts extérieur ~ Poisson(mu) avec
    log lambda = att[dom] + def[ext] + home
    log mu     = att[ext] + def[dom]
et une correction tau sur les scores 0-0, 1-0, 0-1, 1-1 (paramètre rho).
Chaque match pèse exp(-xi * âge_en_jours).

rho = 0 et xi = 0 redonnent le modèle de Poisson indépendant.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

MAX_GOALS = 10


@dataclass
class DixonColes:
    xi: float = 0.0018          # demi-vie ~ 385 jours
    fit_rho: bool = True        # False -> Poisson indépendant
    sum_penalty: float = 100.0  # contrainte d'identifiabilité : somme(att) = 0
    teams_: list[str] = field(default_factory=list)
    params_: np.ndarray | None = None
    converged_: bool = False

    # ------------------------------------------------------------------ fit
    def fit(self, matches: pd.DataFrame, ref_date: pd.Timestamp | None = None,
            warm_start: DixonColes | None = None) -> DixonColes:
        """matches : colonnes date, home, away, fthg, ftag (matchs déjà joués)."""
        df = matches.dropna(subset=["fthg", "ftag"])
        if df.empty:
            raise ValueError("Aucun match pour l'estimation.")
        teams = sorted(set(df["home"]) | set(df["away"]))
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        h = df["home"].map(idx).to_numpy()
        a = df["away"].map(idx).to_numpy()
        x = df["fthg"].to_numpy(dtype=float)
        y = df["ftag"].to_numpy(dtype=float)
        ref = ref_date if ref_date is not None else df["date"].max()
        age = (ref - df["date"]).dt.days.to_numpy(dtype=float)
        w = np.exp(-self.xi * np.clip(age, 0, None))

        theta0 = np.zeros(2 * n + 2)
        theta0[2 * n] = 0.25  # avantage du terrain initial
        if warm_start is not None and warm_start.params_ is not None:
            old = {t: i for i, t in enumerate(warm_start.teams_)}
            on = len(warm_start.teams_)
            for t, i in idx.items():
                if t in old:
                    theta0[i] = warm_start.params_[old[t]]
                    theta0[n + i] = warm_start.params_[on + old[t]]
            theta0[2 * n:] = warm_start.params_[2 * on:]

        m00 = (x == 0) & (y == 0)
        m01 = (x == 0) & (y == 1)
        m10 = (x == 1) & (y == 0)
        m11 = (x == 1) & (y == 1)
        const = gammaln(x + 1) + gammaln(y + 1)
        fit_rho = self.fit_rho
        pen = self.sum_penalty

        def nll(theta: np.ndarray) -> tuple[float, np.ndarray]:
            att, dfn = theta[:n], theta[n:2 * n]
            home, rho = theta[2 * n], (theta[2 * n + 1] if fit_rho else 0.0)
            ll_lam = att[h] + dfn[a] + home
            ll_mu = att[a] + dfn[h]
            lam, mu = np.exp(ll_lam), np.exp(ll_mu)

            tau = np.ones_like(lam)
            tau[m00] = 1 - lam[m00] * mu[m00] * rho
            tau[m01] = 1 + lam[m01] * rho
            tau[m10] = 1 + mu[m10] * rho
            tau[m11] = 1 - rho
            tau = np.clip(tau, 1e-10, None)

            ll = np.log(tau) + x * ll_lam - lam + y * ll_mu - mu - const
            value = -np.sum(w * ll) + pen * att.sum() ** 2

            # dérivées par rapport à log lambda, log mu, rho
            g_lam = x - lam
            g_mu = y - mu
            g_rho = np.zeros_like(lam)
            g_lam[m00] += -lam[m00] * mu[m00] * rho / tau[m00]
            g_mu[m00] += -lam[m00] * mu[m00] * rho / tau[m00]
            g_rho[m00] = -lam[m00] * mu[m00] / tau[m00]
            g_lam[m01] += lam[m01] * rho / tau[m01]
            g_rho[m01] = lam[m01] / tau[m01]
            g_mu[m10] += mu[m10] * rho / tau[m10]
            g_rho[m10] = mu[m10] / tau[m10]
            g_rho[m11] = -1.0 / tau[m11]

            g_lam *= w
            g_mu *= w
            grad = np.zeros_like(theta)
            np.add.at(grad, h, -g_lam)          # att dom
            np.add.at(grad, n + a, -g_lam)      # def ext
            np.add.at(grad, a, -g_mu)           # att ext
            np.add.at(grad, n + h, -g_mu)       # def dom
            grad[2 * n] = -g_lam.sum()
            grad[2 * n + 1] = -np.sum(w * g_rho) if fit_rho else 0.0
            grad[:n] += 2 * pen * att.sum()
            return value, grad

        bounds = [(-3, 3)] * (2 * n) + [(-1, 1), (-0.3, 0.3)]
        res = minimize(nll, theta0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 500})
        self.teams_ = teams
        self.params_ = res.x
        self.converged_ = bool(res.success)
        return self

    # -------------------------------------------------------------- predict
    def _rates(self, home: str, away: str) -> tuple[float, float] | None:
        if self.params_ is None:
            raise RuntimeError("Modèle non estimé.")
        idx = {t: i for i, t in enumerate(self.teams_)}
        if home not in idx or away not in idx:
            return None  # équipe promue sans historique : pas de prédiction
        n = len(self.teams_)
        p = self.params_
        lam = np.exp(p[idx[home]] + p[n + idx[away]] + p[2 * n])
        mu = np.exp(p[idx[away]] + p[n + idx[home]])
        return float(lam), float(mu)

    @property
    def rho(self) -> float:
        return float(self.params_[-1]) if self.fit_rho else 0.0

    def score_matrix(self, home: str, away: str) -> np.ndarray | None:
        rates = self._rates(home, away)
        if rates is None:
            return None
        return score_matrix(*rates, rho=self.rho)

    def predict(self, home: str, away: str) -> dict[str, float] | None:
        m = self.score_matrix(home, away)
        return None if m is None else markets_from_matrix(m)


def _pois(k: np.ndarray, rate: float) -> np.ndarray:
    return np.exp(k * np.log(rate) - rate - gammaln(k + 1))


def score_matrix(lam: float, mu: float, rho: float = 0.0, max_goals: int = MAX_GOALS) -> np.ndarray:
    k = np.arange(max_goals + 1)
    m = np.outer(_pois(k, lam), _pois(k, mu))
    m[0, 0] *= 1 - lam * mu * rho
    m[0, 1] *= 1 + lam * rho
    m[1, 0] *= 1 + mu * rho
    m[1, 1] *= 1 - rho
    m = np.clip(m, 0, None)
    return m / m.sum()


def markets_from_matrix(m: np.ndarray) -> dict[str, float]:
    total = np.add.outer(np.arange(m.shape[0]), np.arange(m.shape[1]))
    return {
        "p_home": float(np.tril(m, -1).sum()),
        "p_draw": float(np.trace(m)),
        "p_away": float(np.triu(m, 1).sum()),
        "p_over25": float(m[total > 2.5].sum()),
        "p_under25": float(m[total < 2.5].sum()),
        "p_btts": float(m[1:, 1:].sum()),
    }
