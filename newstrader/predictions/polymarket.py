"""Polymarket's public market list: READ-ONLY reference data ("what does Polymarket's crowd say?").

No wallet, no keys, no signing and no orders - this only ever reads public JSON with GET requests.
"""

from __future__ import annotations

import asyncio
import time

import httpx

from ..solana.limiter import Limiter
from .http import JsonSource
from .models import PolyMarket, parse_poly_events, parse_poly_markets

GAMMA = "https://gamma-api.polymarket.com"


class PolymarketPublic:
    def __init__(self, client: httpx.AsyncClient | None = None, clock=time.monotonic, wall=time.time,
                 sleep=asyncio.sleep):
        self.limiter = Limiter("Polymarket", 1.0, per_minute=30, clock=clock, wall=wall, sleep=sleep)
        self.http = JsonSource("Polymarket", GAMMA, self.limiter, client=client, sleep=sleep, wall=wall)

    async def close(self) -> None:
        await self.http.close()

    async def top_markets(self, limit: int = 100, tag_slug: str = "") -> list[PolyMarket]:
        """The open markets with the most trading in the last 24 hours."""
        payload = await self.http.get("/markets", {"active": "true", "closed": "false",
                                                   "limit": max(1, min(int(limit), 500)), "order": "volume24hr",
                                                   "ascending": "false", "tag_slug": tag_slug or None})
        return parse_poly_markets(payload)

    async def events(self, tag_slug: str = "", limit: int = 20) -> list[PolyMarket]:
        payload = await self.http.get("/events", {"active": "true", "closed": "false",
                                                  "limit": max(1, min(int(limit), 100)), "tag_slug": tag_slug or None})
        return parse_poly_events(payload)
