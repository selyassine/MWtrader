"""Registre immuable des mouvements du portefeuille.

Le solde n'est jamais stocké : il est toujours recalculé à partir des écritures.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class Entry:
    ts: datetime
    kind: str          # deposit, stake, payout
    amount: float      # + entrée d'argent, - sortie
    ref: str = ""


@dataclass
class Ledger:
    entries: list[Entry] = field(default_factory=list)
    _settled: set[str] = field(default_factory=set, repr=False)
    _running: float = field(default=0.0, repr=False)

    def deposit(self, ts: datetime, amount: float) -> None:
        self._add(Entry(ts, "deposit", amount))

    def stake(self, ts: datetime, amount: float, ref: str) -> None:
        if amount > self.balance + 1e-9:
            raise ValueError("Mise supérieure au solde.")
        self._add(Entry(ts, "stake", -amount, ref))

    def payout(self, ts: datetime, amount: float, ref: str) -> None:
        if ref in self._settled:
            raise ValueError(f"Règlement déjà enregistré pour {ref}.")  # pas de double comptage
        self._settled.add(ref)
        self._add(Entry(ts, "payout", amount, ref))

    def _add(self, e: Entry) -> None:
        self.entries.append(e)
        self._running += e.amount

    @property
    def balance(self) -> float:
        return self._running

    def recompute(self) -> float:
        """Solde recalculé depuis zéro (contrôle de réconciliation)."""
        return sum(e.amount for e in self.entries)
