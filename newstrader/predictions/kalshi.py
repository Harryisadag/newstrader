"""Kalshi's free public market data (no account, no keys). Read-only: nothing here can trade.

Alpaca's paper fills use Kalshi's live quotes, so the prices shown and the built-in desk's fills come from here. Every
call shares one limiter (at most 4 a second and 150 a minute), and list calls follow Kalshi's cursor for a limited
number of pages.
"""

from __future__ import annotations

import asyncio
import time

import httpx

from ..solana.limiter import Limiter
from .http import JsonSource
from .models import (
    TICKER_RE,
    DataError,
    Event,
    Market,
    OrderBook,
    Series,
    Trade,
    parse_events,
    parse_exchange_status,
    parse_market_answer,
    parse_markets,
    parse_orderbook,
    parse_series_answer,
    parse_series_list,
    parse_trades,
)

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
PAGE_MAX = 200
MAX_PAGES = 10
TICKERS_PER_CALL = 20  # markets asked for by ticker in one call


def _ticker(value: str, what: str = "market") -> str:
    t = str(value or "").strip().upper()
    if not TICKER_RE.match(t):
        raise DataError(f"'{str(value)[:40]}' isn't a Kalshi {what} ticker")
    return t


class KalshiPublic:
    def __init__(self, client: httpx.AsyncClient | None = None, clock=time.monotonic, wall=time.time,
                 sleep=asyncio.sleep):
        self.limiter = Limiter("Kalshi", 0.25, per_minute=150, clock=clock, wall=wall, sleep=sleep)
        self.http = JsonSource("Kalshi", KALSHI, self.limiter, client=client, sleep=sleep, wall=wall)

    async def close(self) -> None:
        await self.http.close()

    async def exchange_status(self) -> dict:
        return parse_exchange_status(await self.http.get("/exchange/status"))

    async def series(self, ticker: str) -> Series:
        return parse_series_answer(await self.http.get(f"/series/{_ticker(ticker, 'series')}"))

    async def series_list(self, category: str = "") -> list[Series]:
        return parse_series_list(await self.http.get("/series", {"category": category or None}))

    async def events_page(self, status: str = "open", series_ticker: str = "", nested: bool = False,
                          limit: int = PAGE_MAX, cursor: str = "") -> tuple[list[Event], str]:
        params = {"status": status or None, "series_ticker": _ticker(series_ticker, "series") if series_ticker else None,
                  "with_nested_markets": "true" if nested else None, "limit": max(1, min(int(limit), PAGE_MAX)),
                  "cursor": cursor or None}
        return parse_events(await self.http.get("/events", params))

    async def events(self, status: str = "open", series_ticker: str = "", nested: bool = False,
                     max_pages: int = MAX_PAGES, limit: int = PAGE_MAX) -> list[Event]:
        """Every page of events, up to `max_pages`."""
        out: list[Event] = []
        cursor, seen = "", set()
        for _ in range(max(1, max_pages)):
            page, cursor = await self.events_page(status, series_ticker, nested, limit, cursor)
            out += page
            if not cursor or cursor in seen or not page:
                break
            seen.add(cursor)
        return out

    async def markets_page(self, status: str = "", event_ticker: str = "", series_ticker: str = "",
                           tickers: list[str] | None = None, limit: int = PAGE_MAX,
                           cursor: str = "") -> tuple[list[Market], str]:
        params = {"status": status or None, "event_ticker": _ticker(event_ticker, "event") if event_ticker else None,
                  "series_ticker": _ticker(series_ticker, "series") if series_ticker else None,
                  "tickers": ",".join(_ticker(t) for t in tickers) if tickers else None,
                  "limit": max(1, min(int(limit), PAGE_MAX)), "cursor": cursor or None}
        return parse_markets(await self.http.get("/markets", params))

    async def markets(self, status: str = "", event_ticker: str = "", series_ticker: str = "",
                      max_pages: int = MAX_PAGES) -> list[Market]:
        out: list[Market] = []
        cursor, seen = "", set()
        for _ in range(max(1, max_pages)):
            page, cursor = await self.markets_page(status, event_ticker, series_ticker, cursor=cursor)
            out += page
            if not cursor or cursor in seen or not page:
                break
            seen.add(cursor)
        return out

    async def market(self, ticker: str) -> Market:
        return parse_market_answer(await self.http.get(f"/markets/{_ticker(ticker)}"))

    async def markets_by_ticker(self, tickers: list[str]) -> dict[str, Market]:
        """Fresh quotes for several markets ({ticker: Market}); ones Kalshi doesn't know are left out."""
        wanted = list(dict.fromkeys(_ticker(t) for t in tickers))
        out: dict[str, Market] = {}
        for i in range(0, len(wanted), TICKERS_PER_CALL):
            chunk = wanted[i:i + TICKERS_PER_CALL]
            page, _ = await self.markets_page(tickers=chunk, limit=len(chunk))
            out.update({m.ticker: m for m in page if m.ticker in chunk})
        return out

    async def orderbook(self, ticker: str, depth: int = 5) -> OrderBook:
        return parse_orderbook(await self.http.get(f"/markets/{_ticker(ticker)}/orderbook",
                                                   {"depth": max(1, min(int(depth), 50))}))

    async def trades(self, ticker: str, limit: int = 20) -> list[Trade]:
        rows, _ = parse_trades(await self.http.get("/markets/trades", {"ticker": _ticker(ticker),
                                                                       "limit": max(1, min(int(limit), 100))}))
        return rows
