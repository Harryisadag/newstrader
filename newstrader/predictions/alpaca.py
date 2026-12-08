"""Alpaca's event contracts (Kalshi markets) - PAPER ONLY.

- AlpacaEventData: Alpaca's discovery API (series -> events -> contracts), read-only, with your paper keys.
- AlpacaPredictionBroker: event-contract orders. They can only ever go to Alpaca's PAPER trading API: the address is
  fixed below (no setting or argument can change it), only the paper keys are used, every request checks the host
  first, and nothing is sent while NewsTrader is in live (real-money) mode.

alpaca-py doesn't know event contracts, so these are plain REST calls with the same headers the stock broker uses.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any
from urllib.parse import urlsplit

import httpx

from ..solana.limiter import Limiter
from .http import JsonSource
from .models import DataError, Market, alpaca_rows, num, parse_alpaca_contracts, price, text, when
from .orders import FEE, OrderRejected, OrderRequest

PAPER_TRADING = "https://paper-api.alpaca.markets"
PAPER_HOST = "paper-api.alpaca.markets"
EVENT_DATA = "https://data.alpaca.markets/v1/event_contracts"
EVENT_CLASS = "event_contract"
MAX_PAGES = 5
LIVE_REFUSED = ("Prediction markets are paper only, and NewsTrader is in LIVE (real-money) mode right now - so "
                "prediction orders are switched off. Restart NewsTrader to go back to paper.")
NO_KEYS = "Alpaca paper keys are needed for this (Settings -> API keys)."


def _headers(key: str, secret: str) -> dict:
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def is_event_contract(raw: Any) -> bool:
    return isinstance(raw, dict) and (raw.get("asset_class") == EVENT_CLASS
                                      or str(raw.get("event_outcome") or "").lower() in ("yes", "no"))


def parse_order(raw: dict) -> dict:
    """An Alpaca event-contract order -> the app's order dict."""
    return {"id": text(raw.get("id"), 64), "client_order_id": text(raw.get("client_order_id"), 64),
            "ticker": text(raw.get("symbol"), 100).upper(), "side": text(raw.get("side"), 10).lower(),
            "outcome": text(raw.get("event_outcome"), 5).lower(), "qty": num(raw.get("qty")) or 0.0,
            "filled_qty": num(raw.get("filled_qty")) or 0.0, "filled_avg_price": price(raw.get("filled_avg_price")),
            "limit_price": price(raw.get("limit_price")), "time_in_force": text(raw.get("time_in_force"), 10),
            "status": text(raw.get("status"), 30).lower(), "submitted_at": raw.get("submitted_at") or
            raw.get("created_at"), "filled_at": raw.get("filled_at"), "updated_at": raw.get("updated_at"),
            "reason": text(raw.get("reject_reason") or raw.get("cancel_reason"), 300)}


def parse_position(raw: dict) -> dict:
    qty = num(raw.get("qty")) or 0.0
    avg = price(raw.get("avg_entry_price"))
    cost = num(raw.get("cost_basis"))
    return {"ticker": text(raw.get("symbol"), 100).upper(),
            "outcome": text(raw.get("event_outcome"), 5).lower() or "yes", "qty": qty, "avg_price": avg,
            # what it cost, with the buy fee (Alpaca's cost basis may not include it)
            "cost": round((cost if cost is not None else qty * (avg or 0)) + FEE * qty, 2),
            "broker_value": num(raw.get("market_value")), "broker_price": price(raw.get("current_price"))}


def parse_activity(raw: dict) -> dict:
    return {"id": text(raw.get("id"), 80), "type": text(raw.get("activity_type"), 20).upper(),
            "ticker": text(raw.get("symbol"), 100).upper(), "qty": num(raw.get("qty")),
            "net_amount": num(raw.get("net_amount")), "per_share": num(raw.get("per_share_amount")),
            "description": text(raw.get("description"), 300),
            "date": when(raw.get("transaction_time") or raw.get("date"))}


class AlpacaEventData:
    """Discovery: series by category / tag, a series' events, an event's contracts (read-only)."""

    def __init__(self, key: str, secret: str, client: httpx.AsyncClient | None = None, clock=time.monotonic,
                 wall=time.time, sleep=asyncio.sleep):
        self.limiter = Limiter("Alpaca market data", 0.35, per_minute=150, clock=clock, wall=wall, sleep=sleep)
        self.http = JsonSource("Alpaca market data", EVENT_DATA, self.limiter, client=client,
                               headers=_headers(key, secret), sleep=sleep, wall=wall)

    async def close(self) -> None:
        await self.http.close()

    async def _pages(self, path: str, params: dict, *keys: str) -> list[dict]:
        out: list[dict] = []
        token, seen = "", set()
        for _ in range(MAX_PAGES):
            payload = await self.http.get(path, {**params, "page_token": token or None})
            rows, token = alpaca_rows(payload, *keys)
            out += rows
            if not token or token in seen:
                break
            seen.add(token)
        return out

    async def series(self, categories: list[str] | None = None, tags: list[str] | None = None) -> list[dict]:
        return await self._pages("/series", {"exchanges": "kalshi", "categories": ",".join(categories or []) or None,
                                             "tags": ",".join(tags or []) or None}, "series")

    async def events(self, series_symbols: list[str]) -> list[dict]:
        return await self._pages("/events", {"series_symbols": ",".join(series_symbols)}, "events")

    async def contracts(self, event_symbols: list[str]) -> list[Market]:
        rows = await self._pages("/contracts", {"event_symbols": ",".join(event_symbols)}, "contracts")
        markets, _ = parse_alpaca_contracts(rows)
        return markets


class AlpacaPredictionBroker:
    """Event-contract orders in your Alpaca PAPER account. `is_live` is called before every request: while it says
    live, nothing is sent."""

    kind = "alpaca"
    label = "Alpaca paper account"

    def __init__(self, key: str, secret: str, is_live, client: httpx.AsyncClient | None = None,
                 clock=time.monotonic, wall=time.time, sleep=asyncio.sleep):
        if not key or not secret:
            raise OrderRejected(NO_KEYS)
        self._is_live = is_live
        self.limiter = Limiter("Alpaca paper", 0.3, per_minute=150, clock=clock, wall=wall, sleep=sleep)
        self.http = JsonSource("Alpaca paper trading", PAPER_TRADING, self.limiter, client=client,
                               headers=_headers(key, secret), sleep=sleep, wall=wall, retries=1)

    async def close(self) -> None:
        await self.http.close()

    def _guard(self) -> None:
        """The last check before anything goes to Alpaca: paper mode, and the paper address only."""
        if self._is_live():
            raise OrderRejected(LIVE_REFUSED)
        if self.http.base != PAPER_TRADING or urlsplit(self.http.base).hostname != PAPER_HOST:
            raise OrderRejected("Prediction orders may only go to Alpaca's paper trading address.")

    async def _send(self, method: str, path: str, params: dict | None = None, body: Any = None,
                    ok_statuses: tuple[int, ...] = ()) -> Any:
        self._guard()
        return await self.http.request(method, path, params=params, body=body, ok_statuses=ok_statuses)

    # ---------------------------------------------------------------- orders
    @staticmethod
    def order_body(req: OrderRequest) -> dict:
        """The JSON Alpaca expects (numbers as strings, like its docs)."""
        body = {"symbol": req.ticker, "qty": str(int(req.qty)), "side": req.side, "type": "limit",
                "limit_price": f"{req.limit_price:.2f}", "time_in_force": req.time_in_force,
                "event_outcome": req.outcome}
        if req.time_in_force == "gtd" and req.expires_at is not None:
            body["expires_at"] = req.expires_at.isoformat().replace("+00:00", "Z")
        if req.client_order_id:
            body["client_order_id"] = req.client_order_id
        return body

    async def place(self, req: OrderRequest, market: Market | None = None) -> dict:
        try:
            raw = await self._send("POST", "/v2/orders", body=self.order_body(req))
        except DataError as exc:
            raise OrderRejected(f"Alpaca refused the order: {str(exc).split(': ', 1)[-1]}") from exc
        if not isinstance(raw, dict):
            raise OrderRejected("Alpaca's answer to the order wasn't what NewsTrader expected.")
        return parse_order(raw)

    async def cancel(self, order_id: str) -> None:
        oid = str(order_id or "").strip()
        if not oid or not all(c.isalnum() or c == "-" for c in oid):
            raise OrderRejected("That isn't an order id.")
        await self._send("DELETE", f"/v2/orders/{oid}", ok_statuses=(422,))

    async def orders(self, status: str = "all", after: str | None = None, limit: int = 500) -> list[dict]:
        raw = await self._send("GET", "/v2/orders", params={"status": status, "limit": limit, "after": after,
                                                             "direction": "desc"})
        return [parse_order(o) for o in (raw or []) if is_event_contract(o)]

    async def open_orders(self) -> list[dict]:
        return await self.orders("open")

    async def positions(self) -> list[dict]:
        raw = await self._send("GET", "/v2/positions")
        return [parse_position(p) for p in (raw or []) if is_event_contract(p)]

    async def account(self) -> dict:
        raw = await self._send("GET", "/v2/account")
        if not isinstance(raw, dict):
            raise DataError("Alpaca's account answer wasn't what NewsTrader expected")
        cash = num(raw.get("cash")) or 0.0
        return {"cash": cash, "buying_power": num(raw.get("non_marginable_buying_power")) or cash,
                "equity": num(raw.get("equity")), "account_number": text(raw.get("account_number"), 40)}

    async def activities(self, after: str | None = None, pages: int = 3) -> list[dict]:
        """Recent non-trade activities (settlement payouts show up here, not as fills)."""
        out: list[dict] = []
        token = None
        for _ in range(max(1, pages)):
            raw = await self._send("GET", "/v2/account/activities", params={
                "direction": "desc", "page_size": 100, "after": after, "page_token": token})
            rows = raw if isinstance(raw, list) else alpaca_rows(raw, "activities")[0]
            parsed = [parse_activity(r) for r in rows if isinstance(r, dict)]
            out += [a for a in parsed if a["type"] != "FILL"]
            if len(rows) < 100 or not parsed:
                break
            token = parsed[-1]["id"]
        return out
