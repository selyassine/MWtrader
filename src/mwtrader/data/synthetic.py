"""Championnat synthétique pour les tests et la démo (aucune donnée réelle).

Les vrais paramètres sont connus : on peut vérifier que le modèle les retrouve
et que le pipeline de backtest tourne de bout en bout.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mwtrader.models.dixon_coles import markets_from_matrix, score_matrix


def make_league(n_teams: int = 20, n_seasons: int = 4, seed: int = 0, margin: float = 0.05,
                decision_noise: float = 0.06, closing_noise: float = 0.02,
                league: str = "SYN", start: str = "2020-08-15") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    teams = [f"Team{i:02d}" for i in range(n_teams)]
    att = rng.normal(0, 0.25, n_teams)
    att -= att.mean()
    dfn = rng.normal(0, 0.2, n_teams)
    home, rho = 0.25, -0.08
    rows = []
    date0 = pd.Timestamp(start)
    for s in range(n_seasons):
        fixtures = [(i, j) for i in range(n_teams) for j in range(n_teams) if i != j]
        rng.shuffle(fixtures)
        per_day = n_teams // 2
        for k, (i, j) in enumerate(fixtures):
            day = date0 + pd.Timedelta(days=365 * s + 7 * (k // per_day))
            lam = np.exp(att[i] + dfn[j] + home)
            mu = np.exp(att[j] + dfn[i])
            m = score_matrix(lam, mu, rho)
            flat = rng.choice(m.size, p=m.ravel())
            hg, ag = divmod(flat, m.shape[1])
            true = markets_from_matrix(m)
            p1x2 = np.array([true["p_home"], true["p_draw"], true["p_away"]])
            pou = np.array([true["p_over25"], true["p_under25"]])

            def quote(p: np.ndarray, noise: float) -> np.ndarray:
                q = p * np.exp(rng.normal(0, noise, p.size))
                q = q / q.sum() * (1 + margin)
                return np.maximum(np.round(1 / q, 2), 1.01)

            d, c = quote(p1x2, decision_noise), quote(p1x2, closing_noise)
            do, co = quote(pou, decision_noise), quote(pou, closing_noise)
            ps, ou_ps = quote(p1x2, 0.01), quote(pou, 0.01)
            soft, ou_soft = quote(p1x2, decision_noise), quote(pou, decision_noise)
            rows.append({
                         "ps_h": ps[0], "ps_d": ps[1], "ps_a": ps[2], "ps_o25": ou_ps[0], "ps_u25": ou_ps[1],
                         "soft_h": soft[0], "soft_d": soft[1], "soft_a": soft[2],
                         "soft_o25": ou_soft[0], "soft_u25": ou_soft[1],
                         "max_h": max(soft[0], d[0]), "max_d": max(soft[1], d[1]), "max_a": max(soft[2], d[2]),
                         "max_o25": max(ou_soft[0], do[0]), "max_u25": max(ou_soft[1], do[1]),
                         "date": day, "league": league, "season": f"S{s}", "home": teams[i], "away": teams[j],
                         "fthg": hg, "ftag": ag,
                         "hst": hg + rng.poisson(2.2 * lam), "ast": ag + rng.poisson(2.2 * mu),
                         "dec_h": d[0], "dec_d": d[1], "dec_a": d[2],
                         "close_h": c[0], "close_d": c[1], "close_a": c[2],
                         "dec_o25": do[0], "dec_u25": do[1], "close_o25": co[0], "close_u25": co[1],
                         "true_h": p1x2[0], "true_d": p1x2[1], "true_a": p1x2[2]})
        # mouvement des forces entre saisons
        att += rng.normal(0, 0.05, n_teams)
        att -= att.mean()
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
