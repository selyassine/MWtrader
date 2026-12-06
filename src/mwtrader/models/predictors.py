"""Prédicteurs interchangeables pour le backtest walk-forward.

Chaque prédicteur suit le même contrat :
    prepare(lg)                 -> ajoute des colonnes calculées sans fuite (ex. Elo d'avant-match)
    fit(train, ref_date)        -> estime sur les matchs joués avant ref_date
    predict(row)                -> dict p_home, p_draw, p_away, p_over25, p_under25 (ou None)

Modèles :
    dc     Dixon-Coles sur les buts
    shots  Dixon-Coles sur des « pseudo-buts » mêlant buts et tirs cadrés (proxy d'xG)
    elo    logit ordonné sur l'écart d'Elo (1X2 uniquement)
    blend     moyenne géométrique des trois pour le 1X2, moyenne dc/shots pour l'O/U
    pinnacle  cote Pinnacle d'avant-match sans marge (stratégie value betting)
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from mwtrader.models.dixon_coles import DixonColes
from mwtrader.models.elo import Elo

OneX2 = ("p_home", "p_draw", "p_away")
OU = ("p_over25", "p_under25")


class Predictor(ABC):
    name = "base"

    def prepare(self, lg: pd.DataFrame) -> pd.DataFrame:
        return lg

    @abstractmethod
    def fit(self, train: pd.DataFrame, ref_date: pd.Timestamp) -> Predictor: ...

    @abstractmethod
    def predict(self, row: pd.Series) -> dict[str, float] | None: ...


class DCPredictor(Predictor):
    name = "dc"

    def __init__(self, xi: float = 0.0018, fit_rho: bool = True):
        self.xi, self.fit_rho = xi, fit_rho
        self.model: DixonColes | None = None

    def fit(self, train, ref_date):
        self.model = DixonColes(xi=self.xi, fit_rho=self.fit_rho).fit(train, ref_date=ref_date,
                                                                      warm_start=self.model)
        return self

    def predict(self, row):
        return self.model.predict(row["home"], row["away"])


class ShotsPredictor(Predictor):
    """Les tirs cadrés sont plus stables que les buts : on estime les forces sur
    pseudo_buts = w * buts + (1 - w) * k * tirs_cadrés, où k = buts / tirs cadrés
    observé sur la fenêtre d'entraînement (taux de conversion du championnat)."""
    name = "shots"

    def __init__(self, xi: float = 0.0018, goal_weight: float = 0.3):
        self.xi, self.w = xi, goal_weight
        self.model: DixonColes | None = None

    def fit(self, train, ref_date):
        t = train.dropna(subset=["hst", "ast", "fthg", "ftag"])
        if len(t) < 100:  # saisons sans statistiques de tirs : repli sur les buts
            t, k, w = train, 0.0, 1.0
        else:
            k = (t["fthg"].sum() + t["ftag"].sum()) / max(1.0, t["hst"].sum() + t["ast"].sum())
            w = self.w
        pseudo = t.assign(fthg=w * t["fthg"] + (1 - w) * k * t["hst"].fillna(0),
                          ftag=w * t["ftag"] + (1 - w) * k * t["ast"].fillna(0))
        self.model = DixonColes(xi=self.xi, fit_rho=False).fit(pseudo, ref_date=ref_date, warm_start=self.model)
        return self

    def predict(self, row):
        return self.model.predict(row["home"], row["away"])


class EloPredictor(Predictor):
    """Logit ordonné : P(ext) = s(c1 - b*d), P(ext ou nul) = s(c2 - b*d), d = écart d'Elo / 100."""
    name = "elo"

    def __init__(self, k: float = 20.0, home_advantage: float = 60.0):
        self.k, self.home_advantage = k, home_advantage
        self.params: np.ndarray | None = None

    def prepare(self, lg):
        return Elo(k=self.k, home_advantage=self.home_advantage).pre_match_ratings(lg)

    @staticmethod
    def _probs(theta: np.ndarray, d: np.ndarray) -> np.ndarray:
        c1, gap, b = theta
        c2 = c1 + np.exp(gap)  # garantit c2 > c1
        p_a = expit(c1 - b * d)
        p_ad = expit(c2 - b * d)
        return np.column_stack([1 - p_ad, p_ad - p_a, p_a])

    def fit(self, train, ref_date):
        t = train.dropna(subset=["fthg", "ftag"])
        d = ((t["elo_home"] - t["elo_away"]) / 100.0).to_numpy()
        y = np.select([t["fthg"] > t["ftag"], t["fthg"] == t["ftag"]], [0, 1], 2)
        x0 = self.params if self.params is not None else np.array([-1.0, np.log(1.0), 0.3])

        def nll(theta):
            p = np.clip(self._probs(theta, d)[np.arange(len(y)), y], 1e-12, 1)
            return -np.log(p).sum()

        self.params = minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6}).x
        return self

    def predict(self, row):
        d = np.array([(row["elo_home"] - row["elo_away"]) / 100.0])
        p = self._probs(self.params, d)[0]
        return {"p_home": float(p[0]), "p_draw": float(p[1]), "p_away": float(p[2]),
                "p_over25": float("nan"), "p_under25": float("nan")}


class PinnaclePredictor(Predictor):
    """Pas de modèle : la probabilité est la cote Pinnacle d'avant-match, marge retirée (Shin).

    Sert à la stratégie « value betting » : parier quand un autre bookmaker paie plus
    que le prix équitable du bookmaker le plus précis.
    """
    name = "pinnacle"

    def prepare(self, lg):
        from mwtrader.market.devig import devig_frame
        p1 = devig_frame(lg[["ps_h", "ps_d", "ps_a"]].to_numpy(), "shin")
        pou = devig_frame(lg[["ps_o25", "ps_u25"]].to_numpy(), "shin")
        return lg.assign(_ps_home=p1[:, 0], _ps_draw=p1[:, 1], _ps_away=p1[:, 2],
                         _ps_over=pou[:, 0], _ps_under=pou[:, 1])

    def fit(self, train, ref_date):
        return self

    def predict(self, row):
        if not np.isfinite(row["_ps_home"]):
            return None
        return {"p_home": row["_ps_home"], "p_draw": row["_ps_draw"], "p_away": row["_ps_away"],
                "p_over25": row["_ps_over"], "p_under25": row["_ps_under"]}


class BlendPredictor(Predictor):
    name = "blend"

    def __init__(self, xi: float = 0.0018):
        self.parts = [DCPredictor(xi), ShotsPredictor(xi), EloPredictor()]

    def prepare(self, lg):
        for p in self.parts:
            lg = p.prepare(lg)
        return lg

    def fit(self, train, ref_date):
        for p in self.parts:
            p.fit(train, ref_date)
        return self

    def predict(self, row):
        preds = [p.predict(row) for p in self.parts]
        if any(p is None for p in preds):
            return None
        m = np.array([[p[c] for c in OneX2] for p in preds])
        g = np.exp(np.log(np.clip(m, 1e-12, 1)).mean(axis=0))
        g /= g.sum()
        ou = np.nanmean(np.array([[p[c] for c in OU] for p in preds]), axis=0)
        return {"p_home": g[0], "p_draw": g[1], "p_away": g[2], "p_over25": ou[0], "p_under25": ou[1]}


def make_predictor(name: str, xi: float = 0.0018, fit_rho: bool = True) -> Predictor:
    if name == "dc":
        return DCPredictor(xi, fit_rho)
    if name == "shots":
        return ShotsPredictor(xi)
    if name == "elo":
        return EloPredictor()
    if name == "blend":
        return BlendPredictor(xi)
    if name == "pinnacle":
        return PinnaclePredictor()
    raise ValueError(f"Modèle inconnu : {name}. Choix : dc, shots, elo, blend")


MODELS = ("dc", "shots", "elo", "blend", "pinnacle")
