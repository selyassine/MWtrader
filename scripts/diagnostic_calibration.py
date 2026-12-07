"""Diagnostic : les probabilités « Pinnacle sans marge » sont-elles bien calibrées ?

Sur tous les matchs disponibles (pas seulement nos paris), on compare pour chaque méthode de
retrait de marge et chaque type d'issue (domicile, nul, extérieur) :
    victoires observées  vs  victoires attendues (somme des probabilités)
par tranche de cote. Un écart systématique (z-score élevé, toujours du même signe) indiquerait
un biais de la référence, qui gonflerait artificiellement le CLV de nos paris.

Ce script ne modifie pas la stratégie : c'est un diagnostic.

    python scripts/diagnostic_calibration.py --data-dir data/raw --out reports/diag
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mwtrader.data.loader import load_dir
from mwtrader.market.devig import devig_frame

BUCKETS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 7.0, 100.0]
OUTCOMES = {"H": "Domicile", "D": "Nul", "A": "Extérieur"}


def calibration(df: pd.DataFrame, prefix: str, method: str) -> pd.DataFrame:
    cols = [f"{prefix}_h", f"{prefix}_d", f"{prefix}_a"]
    ok = df[cols].notna().all(axis=1) & (df[cols] > 1).all(axis=1) & df["fthg"].notna()
    d = df[ok]
    probs = devig_frame(d[cols].to_numpy(), method)
    res = np.select([d["fthg"] > d["ftag"], d["fthg"] == d["ftag"]], ["H", "D"], "A")
    rows = []
    for j, o in enumerate("HDA"):
        odds = d[cols[j]].to_numpy()
        p = probs[:, j]
        won = (res == o).astype(float)
        bucket = pd.cut(odds, BUCKETS)
        g = pd.DataFrame({"bucket": bucket, "p": p, "won": won, "var": p * (1 - p)})
        agg = g.groupby("bucket", observed=True).agg(n=("p", "size"), attendu=("p", "sum"),
                                                     observe=("won", "sum"), var=("var", "sum"))
        agg["ecart_%"] = (agg["observe"] / agg["attendu"] - 1) * 100
        agg["z"] = (agg["observe"] - agg["attendu"]) / np.sqrt(agg["var"])
        agg.insert(0, "issue", OUTCOMES[o])
        rows.append(agg.drop(columns="var").reset_index())
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "methode", method)
    out.insert(0, "reference", prefix)
    return out


def log_loss(df: pd.DataFrame, prefix: str, method: str) -> tuple[float, int]:
    cols = [f"{prefix}_h", f"{prefix}_d", f"{prefix}_a"]
    ok = df[cols].notna().all(axis=1) & (df[cols] > 1).all(axis=1) & df["fthg"].notna()
    d = df[ok]
    probs = devig_frame(d[cols].to_numpy(), method)
    y = np.select([d["fthg"] > d["ftag"], d["fthg"] == d["ftag"]], [0, 1], 2)
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-15, 1)).mean()), len(y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out", default="reports/diag")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_dir(a.data_dir)
    df = df[df["date"] >= "2012-07-01"]
    # Clôture Pinnacle : uniquement la vraie colonne Pinnacle (PSCH...), pas les repli moyenne/B365.
    raw_close = df.copy()
    lines = ["# Diagnostic de calibration de la référence Pinnacle", ""]

    tables = []
    for prefix, label in (("ps", "Pinnacle avant-match"), ("close", "Clôture (Pinnacle si dispo)")):
        lines += [f"## {label}", "", "| Méthode | Matchs | Log-loss |", "| --- | --- | --- |"]
        for method in ("shin", "proportional", "power"):
            ll, n = log_loss(raw_close, prefix, method)
            lines.append(f"| {method} | {n} | {ll:.5f} |")
            tables.append(calibration(raw_close, prefix, method))
        lines.append("")
    cal = pd.concat(tables, ignore_index=True)
    cal.to_csv(out / "calibration.csv", index=False)

    lines += ["## Calibration détaillée (Shin, clôture) — écart observé / attendu", "",
              "| Issue | Tranche de cote | Matchs | Attendu | Observé | Écart | z |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    sub = cal[(cal["reference"] == "close") & (cal["methode"] == "shin")]
    for r in sub.itertuples():
        lines.append(f"| {r.issue} | {r.bucket} | {r.n} | {r.attendu:.0f} | {r.observe:.0f} | "
                     f"{(r.observe / r.attendu - 1) * 100:+.1f} % | {r.z:+.2f} |")
    lines += ["", "## Zone de nos paris (cotes 3 à 5), toutes méthodes", "",
              "| Référence | Méthode | Issue | Matchs | Écart | z |", "| --- | --- | --- | --- | --- | --- |"]
    zone = cal[cal["bucket"].astype(str).isin(["(3.0, 3.5]", "(3.5, 4.0]", "(4.0, 5.0]"])]
    z = zone.groupby(["reference", "methode", "issue"]).agg(n=("n", "sum"), attendu=("attendu", "sum"),
                                                          observe=("observe", "sum")).reset_index()
    for r in z.itertuples():
        var_approx = r.attendu * (1 - r.attendu / r.n)
        zz = (r.observe - r.attendu) / np.sqrt(var_approx)
        lines.append(f"| {r.reference} | {r.methode} | {r.issue} | {r.n} | "
                     f"{(r.observe / r.attendu - 1) * 100:+.1f} % | {zz:+.2f} |")
    (out / "diagnostic.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
