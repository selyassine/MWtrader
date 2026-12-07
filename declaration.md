# 0003 — Test supplémentaire sur 2019-2022

Date : 2026-12-07 · Statut : déclaré avant exécution

## Pourquoi

Les saisons 2019/20 à 2021/22 contiennent les cotes Pinnacle (avant-match et clôture) et n'ont servi
ni à choisir la stratégie (validation : 2022-2024) ni au test verrouillé (2024-2026). Elles forment
donc un second échantillon hors échantillon, disponible immédiatement.

## Stratégie testée

Exactement celle de la décision 0002, sans aucun changement :
`--model pinnacle --decision-odds soft --min-ev 0.02`, 22 championnats, Risk Engine par défaut,
capital initial 1 000.

## Période

2019-07-01 -> 2022-06-30, exécutée une seule fois.

## Critères (identiques à 0002)

1. Principal : CLV moyen 1X2 contre la clôture Pinnacle sans marge > 0, p < 0,05 (unilatéral).
2. Secondaire : ROI > 0 (indicatif).
3. Garde-fou : drawdown < 20 %.

Remarque : la saison 2019/20 inclut la période COVID (matchs à huis clos, reprises tardives).
Le résultat sera aussi lu saison par saison.
