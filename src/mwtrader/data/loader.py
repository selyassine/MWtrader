"""Chargement des CSV de football-data.co.uk vers un schéma normalisé.

Schéma de sortie (une ligne par match) :
    date, league, season, home, away, fthg, ftag,
    hs, as_, hst, ast          tirs et tirs cadrés (domicile / extérieur)
    dec_h, dec_d, dec_a        cotes de DÉCISION 1X2 (avant-match)
    close_h, close_d, close_a  cotes de CLÔTURE 1X2 (évaluation uniquement)
    dec_o25, dec_u25, close_o25, close_u25

Les colonnes varient selon les saisons : on prend la première disponible
dans l'ordre de préférence ci-dessous. Vérifier notes.txt sur le site.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

DECISION_PREF = {
    "dec_h": ["B365H", "AvgH", "BbAvH"],
    "dec_d": ["B365D", "AvgD", "BbAvD"],
    "dec_a": ["B365A", "AvgA", "BbAvA"],
    "dec_o25": ["B365>2.5", "Avg>2.5", "BbAv>2.5"],
    "dec_u25": ["B365<2.5", "Avg<2.5", "BbAv<2.5"],
}
CLOSING_PREF = {
    "close_h": ["PSCH", "AvgCH", "B365CH"],
    "close_d": ["PSCD", "AvgCD", "B365CD"],
    "close_a": ["PSCA", "AvgCA", "B365CA"],
    "close_o25": ["PC>2.5", "AvgC>2.5", "B365C>2.5"],
    "close_u25": ["PC<2.5", "AvgC<2.5", "B365C<2.5"],
}


# Cotes d'avant-match Pinnacle (référence « sharp ») et des autres bookmakers
PINNACLE_PREF = {
    "ps_h": ["PSH"], "ps_d": ["PSD"], "ps_a": ["PSA"],
    "ps_o25": ["P>2.5"], "ps_u25": ["P<2.5"],
}
MAX_PREF = {
    "max_h": ["MaxH", "BbMxH"], "max_d": ["MaxD", "BbMxD"], "max_a": ["MaxA", "BbMxA"],
    "max_o25": ["Max>2.5", "BbMx>2.5"], "max_u25": ["Max<2.5", "BbMx<2.5"],
}
SOFT_BOOKS = ["B365", "BW", "IW", "WH", "VC"]  # bookmakers grand public nommés


def _row_max(raw: pd.DataFrame, cols: list[str]) -> pd.Series:
    present = [c for c in cols if c in raw.columns]
    if not present:
        return pd.Series(np.nan, index=raw.index, dtype=float)
    return raw[present].apply(pd.to_numeric, errors="coerce").max(axis=1)


def _first_available(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for col in candidates:
        if col in df.columns:
            out = out.fillna(pd.to_numeric(df[col], errors="coerce"))
    return out


def _parse_dates(s: pd.Series) -> pd.Series:
    """Dates football-data : jj/mm/aa (anciennes saisons) ou jj/mm/aaaa."""
    s = s.astype(str).str.strip()
    long = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    short = pd.to_datetime(s, format="%d/%m/%y", errors="coerce")
    return long.fillna(short)


def _read_raw(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip", low_memory=False)
    # BOM UTF-8 lu en latin-1 (« ï»¿Div »), espaces parasites
    raw.columns = [str(c).replace("\ufeff", "").replace("ï»¿", "").strip() for c in raw.columns]
    return raw.loc[:, ~raw.columns.str.startswith("Unnamed")]


def load_csv(path: str | Path, season: str | None = None, league: str | None = None) -> pd.DataFrame:
    path = Path(path)
    raw = _read_raw(path)
    missing = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"} - set(raw.columns)
    if missing:
        raise ValueError(f"{path.name} : colonnes manquantes {sorted(missing)}")
    raw = raw.dropna(subset=["HomeTeam", "AwayTeam"])
    league = league or (raw["Div"].astype(str) if "Div" in raw.columns else path.stem.split("_")[0])
    df = pd.DataFrame({
        "date": _parse_dates(raw["Date"]),
        "league": league,
        "season": season or path.stem,
        "home": raw["HomeTeam"].str.strip(),
        "away": raw["AwayTeam"].str.strip(),
        "fthg": pd.to_numeric(raw["FTHG"], errors="coerce"),
        "ftag": pd.to_numeric(raw["FTAG"], errors="coerce"),
    })
    for out_col, src in {"hs": "HS", "as_": "AS", "hst": "HST", "ast": "AST"}.items():
        df[out_col] = pd.to_numeric(raw[src], errors="coerce") if src in raw.columns else np.nan
    for out_col, cands in {**DECISION_PREF, **CLOSING_PREF, **PINNACLE_PREF, **MAX_PREF}.items():
        df[out_col] = _first_available(raw, cands)
    for side in ("H", "D", "A"):
        df[f"soft_{side.lower()}"] = _row_max(raw, [f"{b}{side}" for b in SOFT_BOOKS])
    df["soft_o25"] = _first_available(raw, ["B365>2.5"])
    df["soft_u25"] = _first_available(raw, ["B365<2.5"])
    df["source_file"] = path.name
    return df.dropna(subset=["date"]).reset_index(drop=True)


def load_dir(directory: str | Path, leagues: list[str] | None = None) -> pd.DataFrame:
    """Charge tous les CSV d'un dossier. Convention de nommage : <LIGUE>_<SAISON>.csv (ex. E0_2324.csv)."""
    frames = []
    for p in sorted(Path(directory).glob("*.csv")):
        league = p.stem.split("_")[0]
        if leagues and league not in leagues:
            continue
        season = p.stem.split("_")[1] if "_" in p.stem else p.stem
        try:
            frames.append(load_csv(p, season=season, league=league))
        except ValueError as exc:
            warnings.warn(str(exc), stacklevel=2)
    if not frames:
        raise FileNotFoundError(f"Aucun CSV trouvé dans {directory}.")
    return pd.concat(frames, ignore_index=True).sort_values(["date", "league"]).reset_index(drop=True)


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Taux de remplissage par ligue et saison."""
    cols = ["fthg", "hst", "dec_h", "close_h", "ps_h", "soft_h", "max_h", "dec_o25", "ps_o25", "close_o25"]
    return df.groupby(["league", "season"])[cols].apply(lambda g: g.notna().mean()).round(3)
