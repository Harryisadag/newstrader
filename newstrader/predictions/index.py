"""The market index: Kalshi's open markets in the categories you picked, kept in memory (for fast search and news
matching) and in SQLite (so the tab has something to show straight after a restart).

A refresh reads the light list of open events (a capped number of pages), keeps the ones in your categories, then
fetches the markets of a limited number of series per run - the core economy series (Fed, CPI, jobs...) first, then
the ones looked at longest ago - so one refresh never floods Kalshi.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta

from ..db import Database, iso, utcnow
from .models import DataError, Event, Market, when

log = logging.getLogger(__name__)

EVENT_PAGES = 25  # pages of 200 open events read per refresh
SERIES_PER_REFRESH = 40  # series whose markets are fetched per refresh
CORE_SERIES = ("KXFED", "KXFEDDECISION", "KXRATECUTCOUNT", "KXCPI", "KXCPIYOY", "KXCPICORE", "KXPAYROLLS", "KXU3",
               "KXJOBLESSCLAIMS", "KXGDP", "KXAAAGASM", "KXRECSSNBER", "KXTARIFF", "KXGOVSHUT", "KXINXY", "KXBTCY")
# Kalshi's categories (what the tab offers as chips; any category Kalshi sends works too)
KNOWN_CATEGORIES = ("Economics", "Financials", "Politics", "Companies", "Crypto", "Science and Technology",
                    "Climate and Weather", "World", "Health", "Entertainment", "Sports")
_ALIASES = {"tech and science": "science and technology", "science and tech": "science and technology",
            "climate": "climate and weather", "weather": "climate and weather", "finance": "financials",
            "economy": "economics", "company": "companies"}
MARKET_COLS = ("ticker", "event_ticker", "series_ticker", "category", "title", "subtitle", "yes_sub_title",
               "no_sub_title", "event_title", "rules_primary", "rules_secondary", "status", "result",
               "settlement_value", "yes_bid", "yes_ask", "no_bid", "no_ask", "last_price", "previous_price",
               "volume_24h", "volume", "open_interest", "open_time", "close_time", "expected_expiration_time",
               "strike_type", "floor_strike", "cap_strike", "can_close_early", "tags", "quote_at")
QUOTE_COLS = ("status", "result", "settlement_value", "yes_bid", "yes_ask", "no_bid", "no_ask", "last_price",
              "previous_price", "volume_24h", "volume", "open_interest", "close_time", "quote_at")


def norm_category(name: str) -> str:
    c = re.sub(r"[^a-z]+", " ", str(name or "").lower().replace("&", " and ")).strip()
    return _ALIASES.get(c, c)


def in_categories(category: str, wanted: list[str]) -> bool:
    c = norm_category(category)
    return bool(c) and any(c == norm_category(w) for w in wanted)


def _row(m: Market, now: datetime) -> tuple:
    d = {k: getattr(m, k, None) for k in MARKET_COLS if k not in ("tags", "quote_at")}
    for k in ("open_time", "close_time", "expected_expiration_time"):
        d[k] = iso(d[k]) if d[k] else None
    d["can_close_early"] = int(bool(d["can_close_early"]))
    d["tags"] = json.dumps(m.tags or [])
    d["quote_at"] = iso(now)
    return tuple(d[k] for k in MARKET_COLS)


def market_from_row(r: dict) -> Market:
    m = Market(ticker=r["ticker"])
    for k in MARKET_COLS:
        if k in ("ticker", "tags", "quote_at"):
            continue
        v = r.get(k)
        if k in ("open_time", "close_time", "expected_expiration_time"):
            v = when(v)
        elif k == "can_close_early":
            v = bool(v)
        elif k in ("volume_24h", "volume", "open_interest"):
            v = float(v or 0)
        elif v is None and k in ("title", "subtitle", "yes_sub_title", "no_sub_title", "event_title",
                                 "rules_primary", "rules_secondary", "status", "result", "category",
                                 "event_ticker", "series_ticker", "strike_type"):
            v = ""
        setattr(m, k, v)
    try:
        m.tags = json.loads(r.get("tags") or "[]")
    except ValueError:
        m.tags = []
    m.updated_at = when(r.get("quote_at"))
    return m


class MarketIndex:
    def __init__(self, db: Database, now=utcnow):
        self.db = db
        self._now = now
        self.markets: dict[str, Market] = {}
        self.events: dict[str, dict] = {}
        self.series_seen: dict[str, datetime] = {}  # when each series' markets were last fetched
        self.categories_seen: set[str] = set()
        self.last_refresh: dict = {}
        self.version = 0  # goes up whenever the markets change (the news matcher rebuilds its word index then)

    # ------------------------------------------------------------------ memory <-> SQLite
    def load(self) -> int:
        """The open markets saved last time (ones that already closed are left out)."""
        now = iso(self._now())
        rows = self.db.query("SELECT * FROM pm_markets WHERE status IN ('active', 'open') AND "
                             "(close_time IS NULL OR close_time > ?)", (now,))
        self.markets = {r["ticker"]: market_from_row(r) for r in rows}
        self.events = {r["event_ticker"]: r for r in self.db.query("SELECT * FROM pm_events WHERE is_open = 1")}
        self.categories_seen = {e["category"] for e in self.events.values() if e.get("category")}
        self.version += 1
        return len(self.markets)

    def save_markets(self, markets: list[Market]) -> None:
        if not markets:
            return
        now = self._now()
        cols = ", ".join(MARKET_COLS)
        marks = ", ".join("?" for _ in MARKET_COLS)
        updates = ", ".join(f"{c} = excluded.{c}" for c in MARKET_COLS if c != "ticker")
        self.db.executemany(f"INSERT INTO pm_markets ({cols}) VALUES ({marks}) ON CONFLICT(ticker) DO UPDATE SET "
                            f"{updates}", [_row(m, now) for m in markets])

    def save_events(self, events: list[Event]) -> None:
        if not events:
            return
        now = iso(self._now())
        self.db.executemany(
            "INSERT INTO pm_events (event_ticker, series_ticker, category, title, sub_title, mutually_exclusive, "
            "is_open, updated_at) VALUES (?, ?, ?, ?, ?, ?, 1, ?) ON CONFLICT(event_ticker) DO UPDATE SET "
            "series_ticker = excluded.series_ticker, category = excluded.category, title = excluded.title, "
            "sub_title = excluded.sub_title, mutually_exclusive = excluded.mutually_exclusive, is_open = 1, "
            "updated_at = excluded.updated_at",
            [(e.event_ticker, e.series_ticker, e.category, e.title, e.sub_title, int(e.mutually_exclusive), now)
             for e in events])
        for e in events:
            self.events[e.event_ticker] = {"event_ticker": e.event_ticker, "series_ticker": e.series_ticker,
                                           "category": e.category, "title": e.title, "sub_title": e.sub_title,
                                           "mutually_exclusive": int(e.mutually_exclusive), "is_open": 1,
                                           "updated_at": now}
            if e.category:
                self.categories_seen.add(e.category)

    def add(self, markets: list[Market]) -> None:
        """New or fresher markets (open ones stay in memory; closed ones leave it). Combo markets are skipped."""
        keep = [m for m in markets if not m.combo]
        for m in keep:
            ev = self.events.get(m.event_ticker) or {}
            m.category = m.category or ev.get("category", "")
            m.event_title = m.event_title or ev.get("title", "")
            m.series_ticker = m.series_ticker or ev.get("series_ticker", "")
            if m.is_open and (m.close_time is None or m.close_time > self._now()):
                self.markets[m.ticker] = m
            else:
                self.markets.pop(m.ticker, None)
        self.save_markets(keep)
        self.version += 1

    def update_quotes(self, fresh: dict[str, Market]) -> None:
        """Fresh prices (and status / result) for markets already known."""
        if not fresh:
            return
        now = self._now()
        rows = []
        for ticker, m in fresh.items():
            old = self.markets.get(ticker) or self.get(ticker)
            if old is not None:
                for k in QUOTE_COLS:
                    if k != "quote_at":
                        setattr(old, k, getattr(m, k))
                old.updated_at = now
                if not old.is_open:
                    self.markets.pop(ticker, None)
            rows.append(_row(m if old is None else old, now))
        known = {r["ticker"] for r in self.db.query(
            f"SELECT ticker FROM pm_markets WHERE ticker IN ({', '.join('?' for _ in fresh)})", list(fresh))}
        missing = [fresh[t] for t in fresh if t not in known]
        if missing:
            self.save_markets(missing)
        sets = ", ".join(f"{c} = ?" for c in QUOTE_COLS)
        idx = [MARKET_COLS.index(c) for c in QUOTE_COLS]
        self.db.executemany(f"UPDATE pm_markets SET {sets} WHERE ticker = ?",
                            [tuple(r[i] for i in idx) + (r[0],) for r in rows if r[0] in known])

    def get(self, ticker: str) -> Market | None:
        m = self.markets.get(ticker)
        if m is not None:
            return m
        row = self.db.query_one("SELECT * FROM pm_markets WHERE ticker = ?", (ticker,))
        return market_from_row(row) if row else None

    # ------------------------------------------------------------------ refresh from Kalshi
    def _due_series(self, series: list[str], core: list[str], budget: int) -> list[str]:
        never = [s for s in series if s not in self.series_seen]
        first = [s for s in core if s in series or s in CORE_SERIES]
        rest = sorted((s for s in series if s in self.series_seen),
                      key=lambda s: self.series_seen[s])
        out = list(dict.fromkeys(first + never + rest))
        return out[:max(1, budget)]

    async def refresh(self, kalshi, categories: list[str], extra_series: list[str] | None = None,
                      event_pages: int = EVENT_PAGES, series_budget: int = SERIES_PER_REFRESH) -> dict:
        """One refresh: the open events, then the markets of the series that are due. Returns what it did."""
        started = self._now()
        stats = {"at": iso(started), "events": 0, "in_categories": 0, "series": 0, "markets": 0, "error": None}
        try:
            events = await kalshi.events(status="open", nested=False, max_pages=event_pages)
        except DataError as exc:
            stats["error"] = str(exc)
            self.last_refresh = stats
            return stats
        stats["events"] = len(events)
        for e in events:
            if e.category:
                self.categories_seen.add(e.category)
        wanted = [e for e in events if in_categories(e.category, categories)]
        stats["in_categories"] = len(wanted)
        self.save_events(wanted)
        if len(events) < event_pages * 200:  # the whole list was read: events no longer on it have closed
            open_now = {e.event_ticker for e in events}
            gone = [t for t in self.events if t not in open_now]
            for t in gone:
                self.events.pop(t, None)
            if gone:
                self.db.executemany("UPDATE pm_events SET is_open = 0 WHERE event_ticker = ?", [(t,) for t in gone])
                self.markets = {k: m for k, m in self.markets.items() if m.event_ticker not in gone}
        series = list(dict.fromkeys([e.series_ticker for e in wanted if e.series_ticker] + list(extra_series or [])))
        for s in self._due_series(series, list(extra_series or []), series_budget):
            try:
                found = await kalshi.events(status="open", series_ticker=s, nested=True, max_pages=2, limit=100)
            except DataError as exc:
                stats["error"] = str(exc)
                if "too many requests" in str(exc).lower():
                    break
                continue
            self.series_seen[s] = self._now()
            stats["series"] += 1
            self.save_events(found)
            markets = [m for e in found for m in e.markets]
            self.add(markets)
            stats["markets"] += len(markets)
        stats["took_s"] = round((self._now() - started).total_seconds(), 1)
        self.last_refresh = stats
        return stats

    # ------------------------------------------------------------------ for the tab
    def categories(self) -> list[str]:
        seen = {norm_category(c) for c in KNOWN_CATEGORIES}
        extra = sorted(c for c in self.categories_seen if norm_category(c) not in seen)
        return list(KNOWN_CATEGORIES) + extra

    def event_rows(self, category: str = "", query: str = "", limit: int = 100) -> list[dict]:
        """Open events (newest data first), with their market count, total 24-hour volume and soonest close."""
        q = str(query or "").strip().lower()
        words = [w for w in re.split(r"\s+", q) if w]
        by_event: dict[str, list[Market]] = {}
        for m in self.markets.values():
            by_event.setdefault(m.event_ticker, []).append(m)
        out = []
        for ticker, markets in by_event.items():
            ev = self.events.get(ticker) or {}
            cat = ev.get("category") or markets[0].category
            if category and not in_categories(cat, [category]):
                continue
            title = ev.get("title") or markets[0].event_title or markets[0].title
            if words:
                hay = " ".join([ticker.lower(), title.lower(), str(ev.get("sub_title") or "").lower()]
                               + [(m.title + " " + m.yes_sub_title).lower() for m in markets])
                if not all(w in hay for w in words):
                    continue
            top = max(markets, key=lambda m: (m.volume_24h, m.volume))
            closes = [m.close_time for m in markets if m.close_time]
            out.append({"event_ticker": ticker, "series_ticker": ev.get("series_ticker") or markets[0].series_ticker,
                        "title": title, "sub_title": ev.get("sub_title") or "", "category": cat,
                        "markets": len(markets), "volume_24h": round(sum(m.volume_24h for m in markets)),
                        "close_time": iso(min(closes)) if closes else None, "top": top.as_dict()})
        out.sort(key=lambda r: -r["volume_24h"])
        return out[:limit]

    def event_markets(self, event_ticker: str) -> list[Market]:
        rows = [m for m in self.markets.values() if m.event_ticker == event_ticker]
        if not rows:
            rows = [market_from_row(r) for r in self.db.query("SELECT * FROM pm_markets WHERE event_ticker = ?",
                                                              (event_ticker,))]
        return sorted(rows, key=lambda m: (m.floor_strike if m.floor_strike is not None else 0,
                                           -(m.implied_probability or 0), m.ticker))

    def stale_open(self, older_than: timedelta) -> list[str]:
        """Open markets whose quote is older than `older_than`."""
        cutoff = self._now() - older_than
        return [t for t, m in self.markets.items() if m.updated_at is None or m.updated_at < cutoff]

    def summary(self) -> dict:
        return {"markets": len(self.markets), "events": len({m.event_ticker for m in self.markets.values()}),
                "last_refresh": self.last_refresh}

