"""Exécution simulée : accepte tout ordre au prix demandé."""
from __future__ import annotations

from mwtrader.execution.base import ExecutionProvider, Fill, Order


class PaperExecutionProvider(ExecutionProvider):
    name = "paper"
    real_money = False

    def __init__(self) -> None:
        self.orders: list[Order] = []

    def place(self, order: Order) -> Fill:
        if order.stake <= 0 or order.odds <= 1:
            return Fill(order=order, status="rejected", provider=self.name, message="ordre invalide")
        self.orders.append(order)
        return Fill(order=order, status="filled", provider=self.name)
