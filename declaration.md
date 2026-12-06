# 0002 — Stratégie déclarée pour le test verrouillé

Date : 2026-12-06 · Statut : déclarée avant ouverture du test

Cette note est commitée **avant** la première exécution sur la période de test. Rien ci-dessous ne sera modifié après avoir vu les résultats.

## Stratégie

| Paramètre | Valeur |
| --- | --- |
| Probabilité de référence | Cote Pinnacle d'avant-match, marge retirée par la méthode de Shin (`--model pinnacle`) |
| Cotes jouées | Meilleure cote parmi Bet365, Bwin, Interwetten, William Hill, VC Bet (`--decision-odds soft`) |
| EV minimale | 2 % (`--min-ev 0.02`) |
| Marchés | 1X2 et Over/Under 2,5 |
| Championnats | Les 22 de `scripts/download_data.py` |
| Risk Engine | Limites par défaut : ¼ Kelly, mise ≤ 1 %, ≤ 2 % par match, ≤ 10 % ouvert, −3 %/jour, arrêt à −20 % |
| Capital initial | 1 000 |

## Période

- Validation (déjà vue) : 2022-07-01 → 2024-06-30
- **Test verrouillé : 2024-07-01 → 2026-06-30** (saisons 2024/25 et 2025/26), exécuté une seule fois.

## Critères de réussite

1. **Principal** : CLV moyen des paris 1X2 contre la clôture Pinnacle sans marge > 0, avec p < 0,05 (test unilatéral).
2. **Secondaire** : ROI total > 0 (indicatif : non significatif attendu avec ce nombre de paris).
3. **Garde-fou** : drawdown maximal < 20 % (pas d'arrêt du Risk Engine).

## Décision selon le résultat

- Critère principal atteint → paper trading en direct (The Odds API), toujours sans argent réel.
- Critère principal non atteint → la stratégie est abandonnée ; pas de réglage a posteriori sur la période de test.
