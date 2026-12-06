"""Client minimal pour The Odds API v4 (https://the-odds-api.com/liveapi/guides/v4/).

Coût en crédits : /sports gratuit ; /odds = nb de marchés x nb de régions ; /scores avec daysFrom = 2.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

BASE = "https://api.the-odds-api.com/v4"


class OddsApiError(RuntimeError):
    pass


@dataclass
class OddsApiClient:
    api_key: str = field(default_factory=lambda: os.environ.get("ODDS_API_KEY", ""))
    timeout: int = 30
    remaining: str | None = None
    used: str | None = None

    def _get(self, path: str, **params) -> list | dict:
        if not self.api_key:
            raise OddsApiError("ODDS_API_KEY manquante.")
        query = urllib.parse.urlencode({"apiKey": self.api_key, **params})
        req = urllib.request.Request(f"{BASE}{path}?{query}", headers={"User-Agent": "mwtrader/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                self.remaining = r.headers.get("x-requests-remaining", self.remaining)
                self.used = r.headers.get("x-requests-used", self.used)
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise OddsApiError(f"HTTP {exc.code} sur {path} : {body}") from exc

    def sports(self) -> list[dict]:
        return self._get("/sports", all="false")

    def odds(self, sport: str, regions: str = "eu", markets: str = "h2h") -> list[dict]:
        return self._get(f"/sports/{sport}/odds", regions=regions, markets=markets,
                         oddsFormat="decimal", dateFormat="iso")

    def scores(self, sport: str, days_from: int = 3) -> list[dict]:
        return self._get(f"/sports/{sport}/scores", daysFrom=days_from, dateFormat="iso")
