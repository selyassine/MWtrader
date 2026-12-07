# MWtrader — Alpha

Moteur quantitatif de prévision football et de gestion du risque. Il estime les probabilités des matchs (modèle de Dixon-Coles), les compare au marché après retrait de la marge, dimensionne les mises avec un Kelly fractionnaire contrôlé par un Risk Engine déterministe, puis simule les paris dans un backtest chronologique.

L'Alpha répond à une seule question : **le modèle bat-il le marché de clôture ?** Les agents, l'interface et l'exécution réelle viennent après.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                          # 48 tests
```

## Utilisation

```bash
# 1. Démo sur un championnat synthétique (aucune donnée nécessaire)
mwtrader demo
mwtrader demo --market-noise 0.20      # marché de décision moins efficient

# 2. Données réelles
python scripts/download_data.py        # CSV football-data.co.uk -> data/raw/
mwtrader quality                       # taux de remplissage des cotes par saison

# 3. Backtest (période de validation)
mwtrader backtest --start 2022-07-01 --end 2024-06-30 --out reports/validation

# 4. Comparer tous les modèles (dc, shots, elo, blend) -> summary.md
mwtrader compare --start 2022-07-01 --end 2024-06-30 --out reports/compare

# 5. Probabilités pour un match
mwtrader predict --league E0 --home Arsenal --away Chelsea
```

Chaque backtest écrit `report.html`, `results.json`, `bets.csv` et `equity.csv` dans le dossier `--out`.

## Paper trading en direct

Le workflow `Paper trading` fait un relevé complet par jour sur 13 championnats (9 h 17 UTC) et passe chaque heure pour relever la cote de clôture des paris dont le match commence dans l'heure. Les paris sont réglés gratuitement avec les CSV de la saison en cours de football-data.co.uk ; un garde-fou réduit les relevés quand les crédits API baissent. Tableau de bord : https://selyassine.github.io/MWtrader/ Seuls les bookmakers de la liste blanche sont joués (`DEFAULT_BOOKS` dans `live/runner.py`, ou variable `MWTRADER_BOOKS`) ; une cote de plus d'une heure ou une EV supérieure à 15 % est rejetée ; un pari non réglé 3 jours après le match est annulé. Il applique la stratégie déclarée dans `docs/decisions/0002` avec The Odds API (secret `ODDS_API_KEY`) : relevé des cotes Pinnacle et des bookmakers grand public, paris **virtuels** via le Risk Engine, CLV à la clôture, règlement avec les scores. Résultats sur la branche `paper` (`summary.md`, `bets.csv`, `snapshots.csv`).

```bash
mwtrader live-sports                 # championnats disponibles
mwtrader live --state state          # une exécution en local (ODDS_API_KEY dans l'environnement)
```

## Structure

```text
src/mwtrader/
├── data/          loader.py (football-data), synthetic.py (championnat simulé)
├── market/        devig.py (Shin, proportionnel, puissance), ev.py (EV, CLV)
├── models/        dixon_coles.py (gradient analytique), elo.py, predictors.py (dc, shots, elo, blend)
├── risk/          kelly.py (simple et 1X2 simultané), engine.py (Risk Engine)
├── backtest/      walk_forward.py, ledger.py (registre immuable)
├── evaluation/    metrics.py (log-loss, Brier, ECE, Diebold-Mariano, bootstrap, Holm), report.py
├── execution/     base.py (interface + garde-fou argent réel), paper.py
└── cli.py
```

## Modèles

| Nom | Principe |
| --- | --- |
| `dc` | Dixon-Coles sur les buts, pondéré dans le temps |
| `shots` | Dixon-Coles sur des pseudo-buts : 0,3 × buts + 0,7 × k × tirs cadrés (k = taux de conversion du championnat) |
| `elo` | Logit ordonné sur l'écart d'Elo d'avant-match (1X2 seulement) |
| `blend` | Moyenne géométrique des trois pour le 1X2 |

## Règles du moteur

- **Pas de fuite d'information** : chaque prédiction n'utilise que les matchs joués avant la date du bloc.
- **Cote de décision ≠ cote de clôture** : on mise à la cote avant-match ; la clôture sert uniquement à l'évaluation.
- **Risk Engine** : ¼ Kelly, mise ≤ 1 % du capital, exposition ≤ 2 % par match et ≤ 10 % au total, arrêt à −3 % sur la journée et à −20 % depuis le plus haut, cote ≤ 5, EV ≥ 3 %.
- **Registre** : le solde est recalculé à partir des écritures ; un pari ne peut pas être réglé deux fois.
- **Argent réel** : aucun connecteur n'est implémenté. `assert_real_execution_allowed()` bloque tant que `REAL_EXECUTION_ENABLED=false`.

## Protocole

| Période | Saisons | Usage |
| --- | --- | --- |
| Entraînement | 2012/13 – 2021/22 | Estimation |
| Validation | 2022/23 – 2023/24 | Réglages, seuils |
| Test verrouillé | 2024/25 – 2025/26 | Ouvert une seule fois, code gelé |

Critère de passage : log-loss du modèle inférieur à celui du marché de clôture, test de Diebold-Mariano p < 0,05.
