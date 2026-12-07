# Diagnostic de calibration de la référence Pinnacle

## Pinnacle avant-match

| Méthode | Matchs | Log-loss |
| --- | --- | --- |
| shin | 101874 | 1.00408 |
| proportional | 101874 | 1.00427 |
| power | 101874 | 1.00403 |

## Clôture (Pinnacle si dispo)

| Méthode | Matchs | Log-loss |
| --- | --- | --- |
| shin | 106174 | 0.99979 |
| proportional | 106174 | 1.00002 |
| power | 106174 | 0.99977 |

## Calibration détaillée (Shin, clôture) — écart observé / attendu

| Issue | Tranche de cote | Matchs | Attendu | Observé | Écart | z |
| --- | --- | --- | --- | --- | --- | --- |
| Domicile | (1.0, 1.5] | 10488 | 7823 | 7998 | +2.2 % | +3.98 |
| Domicile | (1.5, 2.0] | 26228 | 14569 | 14505 | -0.4 % | -0.80 |
| Domicile | (2.0, 2.5] | 28278 | 12332 | 12298 | -0.3 % | -0.41 |
| Domicile | (2.5, 3.0] | 16616 | 5925 | 5821 | -1.8 % | -1.68 |
| Domicile | (3.0, 3.5] | 9146 | 2747 | 2716 | -1.1 % | -0.72 |
| Domicile | (3.5, 4.0] | 4729 | 1222 | 1173 | -4.0 % | -1.64 |
| Domicile | (4.0, 5.0] | 4485 | 972 | 962 | -1.1 % | -0.38 |
| Domicile | (5.0, 7.0] | 3431 | 564 | 566 | +0.4 % | +0.10 |
| Domicile | (7.0, 100.0] | 2773 | 266 | 260 | -2.2 % | -0.37 |
| Nul | (1.5, 2.0] | 2 | 1 | 1 | -12.5 % | -0.21 |
| Nul | (2.0, 2.5] | 17 | 7 | 11 | +55.0 % | +1.92 |
| Nul | (2.5, 3.0] | 4722 | 1572 | 1617 | +2.8 % | +1.38 |
| Nul | (3.0, 3.5] | 43928 | 12886 | 13142 | +2.0 % | +2.69 |
| Nul | (3.5, 4.0] | 33337 | 8679 | 8724 | +0.5 % | +0.56 |
| Nul | (4.0, 5.0] | 15190 | 3330 | 3295 | -1.0 % | -0.68 |
| Nul | (5.0, 7.0] | 6213 | 1028 | 944 | -8.2 % | -2.87 |
| Nul | (7.0, 100.0] | 2765 | 290 | 280 | -3.4 % | -0.61 |
| Extérieur | (1.0, 1.5] | 3006 | 2184 | 2205 | +1.0 % | +0.87 |
| Extérieur | (1.5, 2.0] | 8104 | 4490 | 4531 | +0.9 % | +0.92 |
| Extérieur | (2.0, 2.5] | 13057 | 5619 | 5763 | +2.6 % | +2.55 |
| Extérieur | (2.5, 3.0] | 15762 | 5559 | 5576 | +0.3 % | +0.28 |
| Extérieur | (3.0, 3.5] | 15652 | 4666 | 4600 | -1.4 % | -1.15 |
| Extérieur | (3.5, 4.0] | 12161 | 3133 | 2998 | -4.3 % | -2.81 |
| Extérieur | (4.0, 5.0] | 15269 | 3300 | 3233 | -2.0 % | -1.31 |
| Extérieur | (5.0, 7.0] | 12544 | 2061 | 2084 | +1.1 % | +0.56 |
| Extérieur | (7.0, 100.0] | 10619 | 948 | 871 | -8.1 % | -2.63 |

## Zone de nos paris (cotes 3 à 5), toutes méthodes

| Référence | Méthode | Issue | Matchs | Écart | z |
| --- | --- | --- | --- | --- | --- |
| close | power | Domicile | 18360 | -1.7 % | -1.37 |
| close | power | Extérieur | 43082 | -2.2 % | -2.72 |
| close | power | Nul | 92455 | +1.4 % | +2.55 |
| close | proportional | Domicile | 18360 | -2.4 % | -1.98 |
| close | proportional | Extérieur | 43082 | -3.1 % | -3.79 |
| close | proportional | Nul | 92455 | +0.5 % | +0.91 |
| close | shin | Domicile | 18360 | -1.8 % | -1.52 |
| close | shin | Extérieur | 43082 | -2.4 % | -2.95 |
| close | shin | Nul | 92455 | +1.1 % | +1.98 |
| ps | power | Domicile | 16869 | +1.1 % | +0.89 |
| ps | power | Extérieur | 42130 | -2.1 % | -2.59 |
| ps | power | Nul | 90519 | +1.5 % | +2.74 |
| ps | proportional | Domicile | 16869 | +0.4 % | +0.28 |
| ps | proportional | Extérieur | 42130 | -3.0 % | -3.68 |
| ps | proportional | Nul | 90519 | +0.6 % | +1.09 |
| ps | shin | Domicile | 16869 | +0.9 % | +0.74 |
| ps | shin | Extérieur | 42130 | -2.3 % | -2.83 |
| ps | shin | Nul | 90519 | +1.2 % | +2.17 |
