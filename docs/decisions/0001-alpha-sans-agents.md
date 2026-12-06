# 0001 — L'Alpha est un moteur quantitatif sans agents

Date : 2026-12-06 · Statut : acceptée

## Contexte

L'objectif final est une application d'agents autonomes qui placent des paris. Un agent automatisé avec un modèle sans avantage perd de l'argent automatiquement, à cause de la marge du bookmaker.

## Décision

1. Construire d'abord le moteur (données, Dixon-Coles, retrait de marge, Risk Engine, backtest).
2. L'exécution réelle reste désactivée (`REAL_EXECUTION_ENABLED=false`) tant que le modèle ne bat pas le marché de clôture sur le test verrouillé.
3. Les agents (phase 2) lisent les sorties du moteur ; ils ne produisent jamais une probabilité ni une mise.

## Conséquences

Le connecteur réel sera écrit pour une plateforme qui autorise les API (bourse de paris), choisie selon le pays d'utilisation.
