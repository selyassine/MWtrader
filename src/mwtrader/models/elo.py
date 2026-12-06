"""Classement Elo football (variable d'entrée, pas un modèle de probabilité 1X2)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Elo:
    k: float = 20.0
    home_advantage: float = 60.0
    initial: float = 1500.0
    ratings: dict[str, float] = field(default_factory=dict)

    def expected_home(self, home: str, away: str) -> float:
        rh = self.ratings.get(home, self.initial) + self.home_advantage
        ra = self.ratings.get(away, self.initial)
        return 1.0 / (1.0 + 10 ** ((ra - rh) / 400.0))

    def update(self, home: str, away: str, hg: int, ag: int) -> None:
        exp_h = self.expected_home(home, away)
        score = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        margin = np.log1p(abs(hg - ag)) + 1.0  # gros écarts : mise à jour plus forte
        delta = self.k * margin * (score - exp_h)
        self.ratings[home] = self.ratings.get(home, self.initial) + delta
        self.ratings[away] = self.ratings.get(away, self.initial) - delta

    def pre_match_ratings(self, matches: pd.DataFrame) -> pd.DataFrame:
        """Ajoute elo_home / elo_away connus AVANT chaque match (pas de fuite)."""
        df = matches.sort_values("date").copy()
        eh, ea = [], []
        for row in df.itertuples():
            eh.append(self.ratings.get(row.home, self.initial))
            ea.append(self.ratings.get(row.away, self.initial))
            if pd.notna(row.fthg) and pd.notna(row.ftag):
                self.update(row.home, row.away, int(row.fthg), int(row.ftag))
        df["elo_home"], df["elo_away"] = eh, ea
        return df
