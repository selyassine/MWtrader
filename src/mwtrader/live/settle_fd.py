"""Règlement gratuit des paris à partir des CSV de la saison en cours (football-data.co.uk).

Évite de dépenser des crédits The Odds API pour les scores. Les noms d'équipes diffèrent
entre les deux sources : on apparie par date (± 1 jour) et par similarité des noms.
"""
from __future__ import annotations

import io
import unicodedata
import urllib.request
from difflib import SequenceMatcher

import pandas as pd

from mwtrader.data.loader import _parse_dates, _read_raw

# Clé The Odds API -> code de championnat football-data
FD_CODES = {
    "soccer_efl_champ": "E1",
    "soccer_england_league1": "E2",
    "soccer_england_league2": "E3",
    "soccer_spain_segunda_division": "SP2",
    "soccer_france_ligue_two": "F2",
    "soccer_germany_bundesliga2": "D2",
    "soccer_italy_serie_b": "I2",
    "soccer_netherlands_eredivisie": "N1",
    "soccer_belgium_first_div": "B1",
    "soccer_portugal_primeira_liga": "P1",
    "soccer_turkey_super_league": "T1",
    "soccer_greece_super_league": "G1",
    "soccer_spl": "SC0",
}
URL = "https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
STOP = {"fc", "afc", "cf", "sc", "ac", "cd", "ud", "sd", "rc", "fk", "sk", "bk", "club", "de", "the",
        "athletic", "calcio", "1907", "1899", "us", "as", "ssc", "sv", "vfl", "vfb", "tsv", "fsv", "spvgg"}


def season_code(ts: pd.Timestamp) -> str:
    y = ts.year if ts.month >= 7 else ts.year - 1
    return f"{y % 100:02d}{(y + 1) % 100:02d}"


def normalize(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = "".join(ch if ch.isalnum() else " " for ch in s)
    words = [w for w in s.split() if w not in STOP]
    return " ".join(words) or s.strip()


def similarity(a: str, b: str) -> float:
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return 0.0
    if na in nb or nb in na:
        return 0.95
    return SequenceMatcher(None, na, nb).ratio()


def fetch_results(code: str, season: str, timeout: int = 30) -> pd.DataFrame:
    req = urllib.request.Request(URL.format(season=season, code=code), headers={"User-Agent": "mwtrader/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = _read_raw(io.BytesIO(r.read()))
    return pd.DataFrame({
        "date": _parse_dates(raw["Date"]),
        "home": raw["HomeTeam"].astype(str).str.strip(),
        "away": raw["AwayTeam"].astype(str).str.strip(),
        "fthg": pd.to_numeric(raw["FTHG"], errors="coerce"),
        "ftag": pd.to_numeric(raw["FTAG"], errors="coerce"),
    }).dropna(subset=["date", "fthg", "ftag"])


def match_result(results: pd.DataFrame, home: str, away: str, kickoff: pd.Timestamp,
                 min_score: float = 0.6) -> tuple[int, int] | None:
    """Trouve le score d'un match : même date (± 1 jour) et noms les plus proches."""
    day = kickoff.tz_convert(None).normalize() if kickoff.tzinfo else kickoff.normalize()
    cands = results[(results["date"] - day).abs() <= pd.Timedelta(days=1)]
    best, best_score = None, 0.0
    for r in cands.itertuples():
        score = (similarity(home, r.home) + similarity(away, r.away)) / 2
        if score > best_score:
            best, best_score = r, score
    if best is None or best_score < min_score:
        return None
    return int(best.fthg), int(best.ftag)
