"""Interface d'exécution. Les agents ne parlent jamais directement à une plateforme."""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from datetime import datetime

from pydantic import BaseModel


class Order(BaseModel):
    event_id: str
    market: str
    outcome: str
    stake: float
    odds: float
    placed_at: datetime


class Fill(BaseModel):
    order: Order
    status: str          # "filled", "rejected"
    provider: str
    message: str = ""


class ExecutionProvider(ABC):
    name: str = "base"
    real_money: bool = False

    @abstractmethod
    def place(self, order: Order) -> Fill: ...


class RealExecutionDisabled(RuntimeError):
    pass


def assert_real_execution_allowed() -> None:
    """Garde-fou : à appeler dans le constructeur de tout adaptateur argent réel."""
    if os.getenv("REAL_EXECUTION_ENABLED", "false").lower() != "true":
        raise RealExecutionDisabled(
            "Exécution réelle désactivée (REAL_EXECUTION_ENABLED=false). "
            "Elle ne s'active qu'après validation du modèle sur le test verrouillé."
        )
