"""Prediction-market data and what each source's answer means (pure functions, no network).

Prices are dollars per contract (0.01-0.99). A contract pays $1.00 if its side wins. Kalshi sends prices as strings
("0.6500"); "no bid" shows as 0 and "no ask" as 1.00 - both become None here.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

OUTCOMES = ("yes", "no")
OPEN_STATUSES = {"active", "open"}
SETTLED_STATUSES = {"settled", "finalized", "determined"}
TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9._\-]{1,99}$")


class DataError(Exception):
    """A source didn't answer, or answered something that makes no sense. The message is meant for the user."""


class RateLimited(DataError):
    """The source asked us to slow down."""


# ---------------------------------------------------------------------------------------------- small helpers
def num(value: Any) -> float | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None  # NaN -> None


def price(value: Any) -> float | None:
    """A dollar price, rounded to 4 places (None if missing)."""
    v = num(value)
    return None if v is None else round(v, 4)


def bid_price(value: Any) -> float | None:
    """A bid of 0 means nobody is buying."""
    v = price(value)
    return v if v is not None and v > 0 else None


def ask_price(value: Any) -> float | None:
    """An ask of 1.00 means nobody is selling."""
    v = price(value)
    return v if v is not None and 0 < v < 1 else None


def when(value: Any) -> datetime | None:
    """An ISO time ("2026-12-09T18:55:00Z") or seconds since 1970 -> aware UTC datetime."""
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, int | float) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(float(value), UTC)
        except (OverflowError, OSError, ValueError):
            return None
    text = str(value).strip()
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def text(value: Any, limit: int = 4000) -> str:
    return str(value or "").strip()[:limit]


def str_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if not isinstance(value, list | tuple):
        return []
    return [str(v).strip() for v in value if str(v or "").strip()]


def _need_dict(payload: Any, what: str) -> dict:
    if not isinstance(payload, dict):
        raise DataError(f"{what}: the answer wasn't what NewsTrader expected")
    return payload


# ---------------------------------------------------------------------------------------------- dataclasses
@dataclass
class Series:
    ticker: str
    title: str = ""
    category: str = ""
    tags: list[str] = field(default_factory=list)
    frequency: str = ""


@dataclass
class Market:
    """One Yes/No question. Prices are for one contract; None = nobody on that side right now."""

    ticker: str
    event_ticker: str = ""
    series_ticker: str = ""
    title: str = ""
    subtitle: str = ""
    yes_sub_title: str = ""
    no_sub_title: str = ""
    status: str = ""
    result: str = ""
    settlement_value: float | None = None  # what one YES contract paid at settlement
    yes_bid: float | None = None
    yes_ask: float | None = None
    no_bid: float | None = None
    no_ask: float | None = None
    last_price: float | None = None
    previous_price: float | None = None
    volume_24h: float = 0.0
    volume: float = 0.0
    open_interest: float = 0.0
    open_time: datetime | None = None
    close_time: datetime | None = None
    expected_expiration_time: datetime | None = None
    rules_primary: str = ""
    rules_secondary: str = ""
    strike_type: str = ""
    floor_strike: float | None = None
    cap_strike: float | None = None
    can_close_early: bool = False
    category: str = ""
    tags: list[str] = field(default_factory=list)
    event_title: str = ""
    combo: bool = False  # a multi-leg "parlay" market (left out of the index)
    source: str = "kalshi"
    updated_at: datetime | None = None

    @property
    def is_open(self) -> bool:
        return self.status in OPEN_STATUSES

    @property
    def is_settled(self) -> bool:
        return self.status in SETTLED_STATUSES and self.result in ("yes", "no", "scalar", "void", "all_no", "all_yes")

    @property
    def spread(self) -> float | None:
        """The Yes spread: ask minus bid (None if a side is missing)."""
        if self.yes_bid is None or self.yes_ask is None:
            return None
        return round(self.yes_ask - self.yes_bid, 4)

    @property
    def implied_probability(self) -> float | None:
        """The crowd's chance of Yes (0-1): the midpoint of bid and ask, else the last trade."""
        if self.yes_bid is not None and self.yes_ask is not None:
            return round((self.yes_bid + self.yes_ask) / 2, 4)
        if self.last_price is not None and 0 < self.last_price < 1:
            return self.last_price
        return self.yes_ask if self.yes_bid is None and self.yes_ask is not None else self.yes_bid

    def ask(self, outcome: str) -> float | None:
        return self.yes_ask if outcome == "yes" else self.no_ask

    def bid(self, outcome: str) -> float | None:
        return self.yes_bid if outcome == "yes" else self.no_bid

    def payout(self, outcome: str) -> float | None:
        """What one contract of `outcome` paid at settlement (None until it is settled)."""
        yes = yes_value(self)
        if yes is None:
            return None
        return yes if outcome == "yes" else round(1 - yes, 4)

    def question(self) -> str:
        """The question in words, with the Yes outcome when the title alone doesn't say it."""
        title = self.title or self.event_title or self.ticker
        extra = self.yes_sub_title or self.subtitle
        if extra and extra.lower() not in title.lower():
            return f"{title} ({extra})"
        return title

    def as_dict(self) -> dict:
        out = {k: getattr(self, k) for k in self.__dataclass_fields__}
        for k in ("open_time", "close_time", "expected_expiration_time", "updated_at"):
            v = out[k]
            out[k] = v.astimezone(UTC).isoformat().replace("+00:00", "Z") if v else None
        out.update(implied_probability=self.implied_probability, spread=self.spread, is_open=self.is_open,
                   question=self.question())
        return out


@dataclass
class Event:
    event_ticker: str
    series_ticker: str = ""
    title: str = ""
    sub_title: str = ""
    category: str = ""
    mutually_exclusive: bool = False
    markets: list[Market] = field(default_factory=list)


@dataclass
class OrderBook:
    """Resting bids for each side, best first. A Yes ask is someone bidding for No: yes ask = 1 - no bid."""

    yes_bids: list[tuple[float, float]] = field(default_factory=list)
    no_bids: list[tuple[float, float]] = field(default_factory=list)

    def yes_asks(self) -> list[tuple[float, float]]:
        return [(round(1 - p, 4), s) for p, s in self.no_bids]

    def no_asks(self) -> list[tuple[float, float]]:
        return [(round(1 - p, 4), s) for p, s in self.yes_bids]

    def top(self, n: int = 5) -> dict:
        return {"yes_bids": self.yes_bids[:n], "yes_asks": self.yes_asks()[:n], "no_bids": self.no_bids[:n],
                "no_asks": self.no_asks()[:n]}


@dataclass
class Trade:
    ticker: str
    yes_price: float | None
    no_price: float | None
    count: float
    taker_side: str
    created_time: datetime | None


@dataclass
class PolyMarket:
    """A Polymarket question (read-only reference)."""

    id: str
    question: str
    slug: str = ""
    outcomes: list[str] = field(default_factory=list)
    prices: list[float | None] = field(default_factory=list)
    volume_24h: float = 0.0
    liquidity: float = 0.0
    end_date: datetime | None = None
    active: bool = False
    closed: bool = False
    group_title: str = ""
    event_title: str = ""

    @property
    def yes_price(self) -> float | None:
        names = [o.lower() for o in self.outcomes]
        if "yes" in names and len(self.prices) == len(names):
            return self.prices[names.index("yes")]
        return None

    def as_dict(self) -> dict:
        return {"id": self.id, "question": self.question, "slug": self.slug, "yes_price": self.yes_price,
                "volume_24h": self.volume_24h, "liquidity": self.liquidity, "active": self.active,
                "closed": self.closed, "event_title": self.event_title,
                "end_date": self.end_date.isoformat().replace("+00:00", "Z") if self.end_date else None,
                "url": f"https://polymarket.com/event/{self.slug}" if self.slug else ""}


def yes_value(m: Market) -> float | None:
    """What one YES contract paid at settlement: $1 or $0, or Kalshi's settlement value for a scalar result."""
    if m.status not in SETTLED_STATUSES:
        return None
    if m.settlement_value is not None and m.result in ("yes", "no", "scalar"):
        return max(0.0, min(1.0, m.settlement_value))
    if m.result in ("yes", "all_yes"):
        return 1.0
    if m.result in ("no", "all_no"):
        return 0.0
    return None


# ---------------------------------------------------------------------------------------------- Kalshi
def parse_market(raw: Any, category: str = "", tags: list[str] | None = None, event_title: str = "") -> Market:
    raw = _need_dict(raw, "Kalshi market")
    ticker = text(raw.get("ticker"), 100).upper()
    if not ticker:
        raise DataError("Kalshi sent a market without a ticker")
    yes_bid, yes_ask = bid_price(raw.get("yes_bid_dollars")), ask_price(raw.get("yes_ask_dollars"))
    no_bid = bid_price(raw.get("no_bid_dollars")) if "no_bid_dollars" in raw else (
        round(1 - yes_ask, 4) if yes_ask is not None else None)
    no_ask = ask_price(raw.get("no_ask_dollars")) if "no_ask_dollars" in raw else (
        round(1 - yes_bid, 4) if yes_bid is not None else None)
    event = text(raw.get("event_ticker"), 100).upper()
    series = text(raw.get("series_ticker"), 60).upper() or event.split("-")[0]
    combo = bool(raw.get("mve_collection_ticker") or raw.get("mve_selected_legs")) or ticker.startswith("KXMVE")
    return Market(
        ticker=ticker, event_ticker=event, series_ticker=series, title=text(raw.get("title"), 500),
        subtitle=text(raw.get("subtitle"), 300), yes_sub_title=text(raw.get("yes_sub_title"), 300),
        no_sub_title=text(raw.get("no_sub_title"), 300), status=text(raw.get("status"), 30).lower(),
        result=text(raw.get("result"), 30).lower(), settlement_value=price(raw.get("settlement_value_dollars")),
        yes_bid=yes_bid, yes_ask=yes_ask, no_bid=no_bid, no_ask=no_ask,
        last_price=price(raw.get("last_price_dollars")), previous_price=price(raw.get("previous_price_dollars")),
        volume_24h=num(raw.get("volume_24h_fp")) or num(raw.get("volume_24h")) or 0.0,
        volume=num(raw.get("volume_fp")) or num(raw.get("volume")) or 0.0,
        open_interest=num(raw.get("open_interest_fp")) or num(raw.get("open_interest")) or 0.0,
        open_time=when(raw.get("open_time")), close_time=when(raw.get("close_time")),
        expected_expiration_time=when(raw.get("expected_expiration_time")),
        rules_primary=text(raw.get("rules_primary")), rules_secondary=text(raw.get("rules_secondary")),
        strike_type=text(raw.get("strike_type"), 30), floor_strike=num(raw.get("floor_strike")),
        cap_strike=num(raw.get("cap_strike")), can_close_early=bool(raw.get("can_close_early")),
        category=category, tags=list(tags or []), event_title=event_title, combo=combo,
        updated_at=when(raw.get("updated_time")))


def parse_market_answer(payload: Any) -> Market:
    """GET /markets/{ticker} -> {"market": {...}}"""
    return parse_market(_need_dict(payload, "Kalshi market").get("market"))


def parse_markets(payload: Any) -> tuple[list[Market], str]:
    """GET /markets -> ([Market], next cursor). Markets that can't be read are skipped."""
    payload = _need_dict(payload, "Kalshi markets")
    rows = payload.get("markets")
    if not isinstance(rows, list):
        raise DataError("Kalshi's market list had no markets")
    out = []
    for raw in rows:
        try:
            out.append(parse_market(raw))
        except DataError:
            continue
    return out, text(payload.get("cursor"), 500)


def parse_event(raw: Any) -> Event:
    raw = _need_dict(raw, "Kalshi event")
    ticker = text(raw.get("event_ticker"), 100).upper()
    if not ticker:
        raise DataError("Kalshi sent an event without a ticker")
    category = text(raw.get("category"), 60)
    title = text(raw.get("title"), 300)
    ev = Event(event_ticker=ticker, series_ticker=text(raw.get("series_ticker"), 60).upper() or ticker.split("-")[0],
               title=title, sub_title=text(raw.get("sub_title"), 300), category=category,
               mutually_exclusive=bool(raw.get("mutually_exclusive")))
    for m in raw.get("markets") or []:
        try:
            market = parse_market(m, category=category, event_title=title)
        except DataError:
            continue
        market.series_ticker = market.series_ticker or ev.series_ticker
        ev.markets.append(market)
    return ev


def parse_events(payload: Any) -> tuple[list[Event], str]:
    """GET /events -> ([Event], next cursor)."""
    payload = _need_dict(payload, "Kalshi events")
    rows = payload.get("events")
    if not isinstance(rows, list):
        raise DataError("Kalshi's event list had no events")
    out = []
    for raw in rows:
        try:
            out.append(parse_event(raw))
        except DataError:
            continue
    return out, text(payload.get("cursor"), 500)


def parse_series(raw: Any) -> Series:
    raw = _need_dict(raw, "Kalshi series")
    ticker = text(raw.get("ticker"), 60).upper()
    if not ticker:
        raise DataError("Kalshi sent a series without a ticker")
    cats = str_list(raw.get("categories"))
    return Series(ticker=ticker, title=text(raw.get("title"), 300),
                  category=text(raw.get("category"), 60) or (cats[0] if cats else ""),
                  tags=str_list(raw.get("tags")), frequency=text(raw.get("frequency"), 30))


def parse_series_answer(payload: Any) -> Series:
    return parse_series(_need_dict(payload, "Kalshi series").get("series"))


def parse_series_list(payload: Any) -> list[Series]:
    rows = _need_dict(payload, "Kalshi series list").get("series")
    if not isinstance(rows, list):
        raise DataError("Kalshi's series list had no series")
    out = []
    for raw in rows:
        try:
            out.append(parse_series(raw))
        except DataError:
            continue
    return out


def _levels(rows: Any) -> list[tuple[float, float]]:
    out = []
    for row in rows or []:
        if isinstance(row, list | tuple) and len(row) >= 2:
            p, s = price(row[0]), num(row[1])
            if p is not None and s is not None and 0 < p < 1 and s > 0:
                out.append((p, s))
    return sorted(out, key=lambda x: -x[0])


def parse_orderbook(payload: Any) -> OrderBook:
    """GET /markets/{ticker}/orderbook -> {"orderbook_fp": {"yes_dollars": [[price, size]...], "no_dollars": ...}}"""
    payload = _need_dict(payload, "Kalshi order book")
    book = payload.get("orderbook_fp") or payload.get("orderbook") or {}
    if not isinstance(book, dict):
        raise DataError("Kalshi's order book wasn't what NewsTrader expected")
    return OrderBook(yes_bids=_levels(book.get("yes_dollars") or book.get("yes")),
                     no_bids=_levels(book.get("no_dollars") or book.get("no")))


def parse_trades(payload: Any) -> tuple[list[Trade], str]:
    payload = _need_dict(payload, "Kalshi trades")
    out = []
    for raw in payload.get("trades") or []:
        if not isinstance(raw, dict):
            continue
        out.append(Trade(ticker=text(raw.get("ticker"), 100).upper(), yes_price=price(raw.get("yes_price_dollars")),
                         no_price=price(raw.get("no_price_dollars")), count=num(raw.get("count_fp")) or 0.0,
                         taker_side=text(raw.get("taker_side"), 10), created_time=when(raw.get("created_time"))))
    return out, text(payload.get("cursor"), 500)


def parse_exchange_status(payload: Any) -> dict:
    payload = _need_dict(payload, "Kalshi exchange status")
    return {"exchange_active": bool(payload.get("exchange_active")), "trading_active": bool(payload.get("trading_active"))}


# ---------------------------------------------------------------------------------------------- Alpaca (discovery)
LIST_KEYS = ("contracts", "event_contracts", "events", "series", "data", "results", "items")


def alpaca_rows(payload: Any, *keys: str) -> tuple[list[dict], str]:
    """An Alpaca list answer -> (rows, next_page_token). Alpaca's docs don't show the wrapper of the event-contract
    lists, so a bare list or any of the usual keys is accepted."""
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)], ""
    payload = _need_dict(payload, "Alpaca")
    for key in (*keys, *LIST_KEYS):
        rows = payload.get(key)
        if isinstance(rows, list):
            return [r for r in rows if isinstance(r, dict)], text(payload.get("next_page_token"), 500)
        if isinstance(rows, dict) and rows and all(isinstance(v, dict) for v in rows.values()):
            return [{"symbol": k, **v} for k, v in rows.items()], text(payload.get("next_page_token"), 500)
    if "symbol" in payload:
        return [payload], ""
    raise DataError("Alpaca's answer had no list in it")


def parse_alpaca_contract(raw: Any) -> Market:
    """One contract from Alpaca's discovery API (no prices - those come from Kalshi)."""
    raw = _need_dict(raw, "Alpaca contract")
    symbol = text(raw.get("symbol"), 100).upper()
    if not symbol:
        raise DataError("Alpaca sent a contract without a symbol")
    status = text(raw.get("exchange_status") or raw.get("status"), 30).lower()
    cats = str_list(raw.get("categories"))
    event = text(raw.get("event_symbol"), 100).upper()
    return Market(ticker=symbol, event_ticker=event, series_ticker=event.split("-")[0] if event else "",
                  title=text(raw.get("title"), 500), subtitle=text(raw.get("subtitle"), 300), status=status,
                  result=text(raw.get("result"), 30).lower(), open_time=when(raw.get("open_ts")),
                  close_time=when(raw.get("close_ts")),
                  expected_expiration_time=when(raw.get("expected_resolution_ts")),
                  rules_primary=text(raw.get("rules_primary")), rules_secondary=text(raw.get("rules_secondary")),
                  can_close_early=bool(raw.get("can_close_early")), category=cats[0] if cats else "",
                  tags=str_list(raw.get("tags")), source="alpaca", updated_at=when(raw.get("updated_at")))


def parse_alpaca_contracts(payload: Any) -> tuple[list[Market], str]:
    rows, token = alpaca_rows(payload, "contracts", "event_contracts")
    out = []
    for raw in rows:
        try:
            out.append(parse_alpaca_contract(raw))
        except DataError:
            continue
    return out, token


# ---------------------------------------------------------------------------------------------- Polymarket
def _json_list(value: Any) -> list:
    """Polymarket sends some lists as JSON text ('["Yes", "No"]')."""
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            out = json.loads(value)
        except ValueError:
            return []
        return out if isinstance(out, list) else []
    return []


def parse_poly_market(raw: Any, event_title: str = "") -> PolyMarket:
    raw = _need_dict(raw, "Polymarket market")
    mid = text(raw.get("id"), 40)
    question = text(raw.get("question"), 500)
    if not mid or not question:
        raise DataError("Polymarket sent a market without an id or question")
    events = raw.get("events") if isinstance(raw.get("events"), list) else []
    ev_title = event_title or (text(events[0].get("title"), 300) if events and isinstance(events[0], dict) else "")
    return PolyMarket(id=mid, question=question, slug=text(raw.get("slug"), 300),
                      outcomes=[str(o) for o in _json_list(raw.get("outcomes"))],
                      prices=[price(p) for p in _json_list(raw.get("outcomePrices"))],
                      volume_24h=num(raw.get("volume24hr")) or 0.0,
                      liquidity=num(raw.get("liquidityNum")) or num(raw.get("liquidity")) or 0.0,
                      end_date=when(raw.get("endDate")), active=bool(raw.get("active")),
                      closed=bool(raw.get("closed")), group_title=text(raw.get("groupItemTitle"), 200),
                      event_title=ev_title)


def parse_poly_markets(payload: Any) -> list[PolyMarket]:
    rows = payload if isinstance(payload, list) else _need_dict(payload, "Polymarket").get("data")
    if not isinstance(rows, list):
        raise DataError("Polymarket's answer had no market list")
    out = []
    for raw in rows:
        try:
            out.append(parse_poly_market(raw))
        except DataError:
            continue
    return out


def parse_poly_events(payload: Any) -> list[PolyMarket]:
    """GET /events -> every market of every event (each knows its event's title)."""
    rows = payload if isinstance(payload, list) else _need_dict(payload, "Polymarket").get("data")
    if not isinstance(rows, list):
        raise DataError("Polymarket's answer had no event list")
    out = []
    for ev in rows:
        if not isinstance(ev, dict):
            continue
        title = text(ev.get("title"), 300)
        for raw in ev.get("markets") or []:
            try:
                out.append(parse_poly_market(raw, event_title=title))
            except DataError:
                continue
    return out
