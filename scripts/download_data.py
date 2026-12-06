"""Télécharge les CSV de football-data.co.uk dans data/raw/ (à lancer sur ta machine).

    python scripts/download_data.py                        # 5 grands championnats, 2012/13 -> 2025/26
    python scripts/download_data.py --leagues E0 --from 2019

Fichiers nommés <LIGUE>_<SAISON>.csv, ex. E0_2324.csv.
Codes : E0 Premier League, SP1 Liga, I1 Serie A, D1 Bundesliga, F1 Ligue 1 ;
E1-E3 et EC divisions anglaises inférieures, SC0-SC3 Écosse, D2, I2, SP2, F2 deuxièmes divisions,
N1 Pays-Bas, B1 Belgique, P1 Portugal, T1 Turquie, G1 Grèce.
"""
from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

BASE = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"

TOP5 = ["E0", "SP1", "I1", "D1", "F1"]
# Divisions inférieures et autres pays : marchés a priori moins efficients
SECONDARY = ["E1", "E2", "E3", "EC", "SC0", "SC1", "SC2", "SC3", "D2", "I2", "SP2", "F2",
             "N1", "B1", "P1", "T1", "G1"]


def season_codes(first: int, last: int) -> list[str]:
    return [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(first, last + 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leagues", nargs="*", default=TOP5 + SECONDARY)
    ap.add_argument("--from", dest="first", type=int, default=2012, help="année de début de la 1re saison")
    ap.add_argument("--to", dest="last", type=int, default=2025, help="année de début de la dernière saison")
    ap.add_argument("--out", default="data/raw")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for league in a.leagues:
        for season in season_codes(a.first, a.last):
            dest = out / f"{league}_{season}.csv"
            if dest.exists():
                continue
            url = BASE.format(season=season, league=league)
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    dest.write_bytes(r.read())
                print(f"ok   {dest.name}")
            except Exception as exc:  # saison absente, réseau…
                print(f"skip {dest.name}: {exc}")
            time.sleep(0.5)  # rester poli avec le serveur


if __name__ == "__main__":
    main()
