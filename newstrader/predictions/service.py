"""The prediction-markets service (PAPER ONLY), while Settings -> Prediction markets is on:

- the market index: Kalshi's open markets in your categories, refreshed every few minutes (and on demand)
- the desk: every 20 s fresh Kalshi quotes for what you hold, have orders on, watch or just looked at; the built-in
  desk fills / expires its waiting orders and settles resolved markets; with Alpaca it mirrors the paper account's
  event-contract orders and positions
- settlements: Alpaca's payouts (account activities) and the AI scoreboard's resolutions, every 5 minutes
- news: each story the pipeline saw is matched to the markets it may move (matching.py); with Pro AI running, each
  match is a question "what's the probability this resolves YES?" (ai.py), stored with the market's price at that
  moment. An edge after fees of 8+ points is a signal: watch (written down), review (Approve places the paper order)
  or auto (paper auto-trades within the hard limits, only once the scoreboard unlocks it)

Turned off, it makes no network calls at all. Live (real-money) mode switches prediction orders off completely.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import timedelta

from ..context import AppContext
from ..db import iso, parse_iso, utcnow
from ..llm.client import ChatError
from . import ai as AI
from . import scoreboard
from .alpaca import AlpacaPredictionBroker
from .index import CORE_SERIES, MarketIndex
from .kalshi import KalshiPublic
from .matching import Matcher, tokens
from .models import TICKER_RE, DataError, Market, yes_value
from .orders import FEE, OPEN_ORDER_STATES, OrderRejected, make_request, sale, side_name, ticket
from .polymarket import PolymarketPublic
from .risk import RiskState, Verdict, check_order
from .sim import RESET_PHRASE, SimPredictionBroker

log = logging.getLogger(__name__)

DESK_EVERY = 20.0
SETTLE_EVERY = 300.0
CACHE_SECONDS = 15.0
VIEWED_MINUTES = 10  # a market you opened keeps getting fresh quotes this long
NEWS_MAX = 200
AI_QUEUE_MAX = 40
AI_MAX_WAIT = 900.0  # a question older than this is dropped (the news is stale)
AI_TIMEOUT = 60.0
RESOLVE_PER_RUN = 60
POLY_EVERY = 1800.0
OFF_TEXT = "Prediction markets are off (Settings -> Prediction markets)"
NEEDS_PRO = ("Probability signals need Pro AI (Settings -> Pro AI). Without it this tab still shows which news may "
             "move which markets, but makes no probability calls.")


class Refused(OrderRejected):
    """An order the checks stopped. Carries the checks for the screen."""

    def __init__(self, message: str, verdict: Verdict | None = None):
        super().__init__(message)
        self.verdict = verdict


@dataclass
class NewsJob:
    news_id: int | None
    title: str
    body: str
    source: str
    kind: str
    url: str = ""
    queued_at: float = field(default_factory=time.monotonic)


@dataclass
class AIJob:
    news: NewsJob
    ticker: str
    queued_at: float = field(default_factory=time.monotonic)


class PredictionService:
    name = "predictions"

    def __init__(self, ctx: AppContext, kalshi: KalshiPublic | None = None, poly: PolymarketPublic | None = None,
                 alpaca_factory=None, now=utcnow, mono=time.monotonic):
        self.ctx = ctx
        self.kalshi = kalshi or KalshiPublic()
        self.poly = poly or PolymarketPublic()
        self._alpaca_factory = alpaca_factory or AlpacaPredictionBroker
        self._now = now
        self._mono = mono
        self.index = MarketIndex(ctx.db, now)
        self.matcher = Matcher()
        self.broker = None
        self._broker_key: tuple | None = None
        self.cache: dict = {}
        self.news: deque[NewsJob] = deque(maxlen=NEWS_MAX)
        self.ai_jobs: deque[AIJob] = deque(maxlen=AI_QUEUE_MAX)
        self._ai_times: deque[float] = deque()
        self._asked: set[tuple] = set()
        self.ai_stats = {"asked": 0, "failed": 0, "signals": 0, "dropped": 0}
        self.viewed: dict[str, float] = {}
        self.errors: dict[str, str] = {}
        self.last: dict[str, str] = {}
        self._poly: tuple[float, list] = (-1e9, [])
        self._auto: tuple[float, tuple[bool, str]] = (-1e9, (False, ""))
        self._order_lock = asyncio.Lock()
        self._index_lock = asyncio.Lock()
        self._tasks: list[asyncio.Task] = []
        self._wake = {k: asyncio.Event() for k in ("index", "desk", "settle", "news", "ai")}

    @property
    def s(self):
        return self.ctx.config.settings.predictions

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        await asyncio.to_thread(self.index.load)
        seen = {"on": self.s.enabled, "cats": tuple(self.s.categories)}

        def on_settings(settings) -> None:  # called from whichever thread saved the settings
            now = {"on": settings.predictions.enabled, "cats": tuple(settings.predictions.categories)}
            if now != seen and not loop.is_closed():
                seen.update(now)
                loop.call_soon_threadsafe(self.kick)

        self.ctx.config.on_change(on_settings)
        loops = (("index", lambda: float(self.s.refresh_minutes) * 60, self.refresh_index),
                 ("desk", lambda: DESK_EVERY, self.desk_tick),
                 ("settle", lambda: SETTLE_EVERY, self.settle_tick),
                 ("news", lambda: 30.0, self.news_step),
                 ("ai", lambda: 2.0 if self.ai_jobs else 30.0, self.ai_step))
        for name, every, step in loops:
            self._tasks.append(asyncio.create_task(self._loop(name, every, step), name=f"predictions-{name}"))
        self._status()

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._tasks.clear()
        for client in (self.kalshi, self.poly, self.broker):
            with contextlib.suppress(Exception):
                if hasattr(client, "close"):
                    await client.close()

    def kick(self) -> None:
        for event in self._wake.values():
            event.set()
        self._status()

    async def run_step(self, name: str, step) -> None:
        if not self.s.enabled:
            self.errors.clear()
            return
        try:
            await step()
            self.errors.pop(name, None)
        except Exception as exc:
            self.errors[name] = f"{type(exc).__name__}: {exc}"[:300]
            log.warning("Prediction markets (%s): %s", name, exc)
            log.debug("predictions traceback", exc_info=True)

    async def _loop(self, name: str, every, step) -> None:
        while True:
            await self.run_step(name, step)
            self._status()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake[name].wait(), every())
            self._wake[name].clear()

    def _publish(self, what: str, **extra) -> None:
        self.ctx.bus.publish("predictions", {"what": what, **extra})

    async def _alert(self, kind: str, title: str, message: str, level: str = "trade") -> None:
        alerts = self.ctx.service("alerts")
        if alerts is not None:
            with contextlib.suppress(Exception):
                await alerts.send(kind, title, message, level)
                return
        self.ctx.bus.publish("toast", {"kind": level, "title": title, "message": message})

    # ------------------------------------------------------------------ where orders go
    def desk_kind(self) -> str:
        """"alpaca" (your Alpaca PAPER account) or "simulator" (the built-in prediction paper desk)."""
        if self.s.desk == "simulator":
            return "simulator"
        trader = self.ctx.service("trader")
        if getattr(trader, "broker_kind", "") == "alpaca" and self.ctx.keys.keys.has_alpaca_paper:
            return "alpaca"
        return "simulator"

    def get_broker(self):
        kind = self.desk_kind()
        k = self.ctx.keys.keys
        key = (kind, k.alpaca_paper_key if kind == "alpaca" else "")
        if self.broker is None or key != self._broker_key:
            old = self.broker
            if kind == "alpaca":
                # only ever the PAPER keys; the broker itself refuses everything while live mode is on
                self.broker = self._alpaca_factory(k.alpaca_paper_key, k.alpaca_paper_secret,
                                                   lambda: self.ctx.state.live_armed)
            else:
                self.broker = SimPredictionBroker(self.ctx.db, self.s.sim_starting_cash, now=self._now)
            self._broker_key = key
            self.cache = {}
            if old is not None and hasattr(old, "close") and self.ctx.loop is not None:
                with contextlib.suppress(RuntimeError):
                    asyncio.get_running_loop().create_task(old.close())
        return self.broker

    async def account_state(self, force: bool = False) -> dict:
        """The account, positions and open orders (reused for 15 s)."""
        broker = self.get_broker()
        c = self.cache
        if not force and c.get("kind") == broker.kind and self._mono() - c.get("at", -1e9) < CACHE_SECONDS:
            return c
        acct = await broker.account()
        positions = await broker.positions()
        orders = await broker.open_orders()
        self.cache = {"kind": broker.kind, "at": self._mono(), "account": acct, "positions": positions,
                      "orders": orders}
        return self.cache

    async def risk_state(self) -> RiskState:
        st = await self.account_state(force=True)
        held = {p["ticker"]: {"outcome": p["outcome"], "qty": p["qty"]} for p in st["positions"] if p["qty"]}
        waiting = sum(max(0.0, float(o["qty"] or 0) - float(o.get("filled_qty") or 0)) * float(o["limit_price"] or 0)
                      + FEE * max(0.0, float(o["qty"] or 0) - float(o.get("filled_qty") or 0))
                      for o in st["orders"] if o.get("side") == "buy")
        exposure = sum(float(p["cost"] or 0) for p in st["positions"]) + waiting
        since = iso(self._now() - timedelta(days=7))
        last = {r["ticker"]: parse_iso(r["at"]) for r in self.ctx.db.query(
            "SELECT ticker, MAX(submitted_at) AS at FROM pm_orders WHERE book = ? AND submitted_at >= ? GROUP BY ticker",
            (self.broker.kind, since))}
        cash = float(st["account"].get("buying_power") or 0)
        if self.broker.kind == "alpaca":
            cash -= waiting  # Alpaca's figure may not hold back for waiting event-contract buys
        return RiskState(enabled=self.s.enabled, live=self.ctx.state.live_armed, killed=self.ctx.state.kill_engaged,
                         halted=self.ctx.state.halted_today,
                         halted_reason=self.ctx.db.kv_get("halted_reason", "") or "", cash=round(cash, 2),
                         exposure=round(exposure, 2), open_markets=len(held), held=held, open_orders=st["orders"],
                         last_trade_at=last)

    # ------------------------------------------------------------------ markets
    async def fresh_market(self, ticker: str) -> Market:
        """A fresh Kalshi quote, merged with what the index knows (category, event title)."""
        m = await self.kalshi.market(ticker)
        known = self.index.get(m.ticker)
        if known is not None:
            m.category = m.category or known.category
            m.event_title = m.event_title or known.event_title
            m.tags = m.tags or known.tags
        else:
            ev = self.index.events.get(m.event_ticker) or {}
            m.category, m.event_title = ev.get("category", ""), ev.get("title", "")
        if known is None and not m.combo:
            self.index.add([m])
        else:
            self.index.update_quotes({m.ticker: m})
        return m

    async def refresh_index(self) -> dict:
        async with self._index_lock:
            extra = list(CORE_SERIES)
            extra += [t.split("-")[0] for t in self._followed_tickers()]
            stats = await self.index.refresh(self.kalshi, list(self.s.categories), extra_series=extra)
            await asyncio.to_thread(self.matcher.rebuild, list(self.index.markets.values()), self.index.version)
            self.last["index"] = iso(self._now())
            self._publish("index", **{k: v for k, v in stats.items() if k != "at"})
            return stats

    async def refresh_now(self) -> dict:
        if not self.s.enabled:
            raise RuntimeError(OFF_TEXT)
        stats = await self.refresh_index()
        self._status()
        return stats

    def _followed_tickers(self) -> list[str]:
        db = self.ctx.db
        out = [r["ticker"] for r in db.query("SELECT ticker FROM pm_watchlist")]
        out += [r["ticker"] for r in db.query("SELECT DISTINCT ticker FROM pm_positions WHERE status = 'open'")]
        out += [r["ticker"] for r in db.query("SELECT DISTINCT ticker FROM pm_orders WHERE status IN "
                                              "('new', 'accepted', 'pending_new', 'partially_filled', 'held')")]
        cutoff = self._mono() - VIEWED_MINUTES * 60
        out += [t for t, at in self.viewed.items() if at >= cutoff]
        for p in self.cache.get("positions") or []:
            out.append(p["ticker"])
        return list(dict.fromkeys(out))

    # ------------------------------------------------------------------ the desk
    async def desk_tick(self) -> dict:
        broker = self.get_broker()
        tickers = self._followed_tickers()
        quotes: dict[str, Market] = {}
        if tickers:
            try:
                quotes = await self.kalshi.markets_by_ticker(tickers)
            except DataError as exc:
                self.errors["quotes"] = str(exc)
            else:
                self.errors.pop("quotes", None)
                self.index.update_quotes(quotes)
        changed = 0
        if broker.kind == "simulator":
            changed += len(broker.process(quotes, killed=self.ctx.state.kill_engaged))
            for m in quotes.values():
                if m.is_settled:
                    for row in broker.settle(m):
                        changed += 1
                        await self._settled_alert(row, m)
        else:
            changed += await self._sync_alpaca(broker)
        await self.account_state(force=True)
        self.last["desk"] = iso(self._now())
        if changed:
            self._publish("desk")
        return {"quotes": len(quotes), "changed": changed}

    async def _settled_alert(self, row: dict, m: Market) -> None:
        won = row["payout"] > 0
        word = f"won ${row['payout']:,.2f}" if won else "lost"
        await self._alert("trade_filled", f"Prediction settled: {side_name(row['outcome'])} {word}",
                          f"{m.question()[:150]} resolved {m.result.upper() or '?'}. P/L ${row['pnl']:+,.2f} "
                          "(paper, after fees).", "trade")

    async def _sync_alpaca(self, broker) -> int:
        """Mirror the Alpaca paper account's event-contract orders (last 7 days) into pm_orders."""
        db = self.ctx.db
        orders = await broker.orders("all", after=iso(self._now() - timedelta(days=7)))
        changed = 0
        for o in orders:
            row = db.query_one("SELECT * FROM pm_orders WHERE book = 'alpaca' AND broker_order_id = ?", (o["id"],))
            values = {"status": o["status"], "filled_qty": o["filled_qty"], "filled_avg_price": o["filled_avg_price"],
                      "fees": round(FEE * (o["filled_qty"] or 0), 2), "filled_at": o.get("filled_at"),
                      "updated_at": o.get("updated_at") or iso(self._now()), "reason": o.get("reason") or ""}
            if row is None:
                self._mirror(o, origin="alpaca")
                changed += 1
                continue
            if any(row.get(k) != v for k, v in values.items() if k != "updated_at"):
                db.update("pm_orders", row["id"], values)
                changed += 1
            if o["side"] == "sell" and o["status"] == "filled" and row.get("realized_pnl") is None:
                cost = self._avg_cost("alpaca", o["ticker"], o["outcome"]) * (o["filled_qty"] or 0)
                done = sale(int(o["filled_qty"] or 0), o["filled_avg_price"] or 0, cost)
                db.update("pm_orders", row["id"], {"realized_pnl": done["pnl"]})
        return changed

    def _avg_cost(self, book: str, ticker: str, outcome: str) -> float:
        """What one contract cost on average (with the buy fee), from the filled buys."""
        r = self.ctx.db.query_one(
            "SELECT SUM(filled_qty * filled_avg_price + fees) AS paid, SUM(filled_qty) AS n FROM pm_orders WHERE "
            "book = ? AND ticker = ? AND outcome = ? AND side = 'buy' AND filled_qty > 0", (book, ticker, outcome))
        return float(r["paid"] or 0) / float(r["n"]) if r and r["n"] else 0.0

    def _mirror(self, o: dict, origin: str, signal_id: int | None = None) -> None:
        self.ctx.db.execute(
            "INSERT INTO pm_orders (book, broker_order_id, client_order_id, ticker, side, outcome, qty, limit_price, "
            "time_in_force, status, filled_qty, filled_avg_price, fees, submitted_at, filled_at, updated_at, "
            "signal_id, origin, reason) VALUES ('alpaca', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(book, broker_order_id) DO UPDATE SET status = excluded.status, filled_qty = "
            "excluded.filled_qty, filled_avg_price = excluded.filled_avg_price, fees = excluded.fees, "
            "updated_at = excluded.updated_at",
            (o["id"], o.get("client_order_id"), o["ticker"], o["side"], o["outcome"], o["qty"], o["limit_price"],
             o.get("time_in_force"), o["status"], o["filled_qty"], o["filled_avg_price"],
             round(FEE * (o["filled_qty"] or 0), 2), o.get("submitted_at") or iso(self._now()), o.get("filled_at"),
             o.get("updated_at") or iso(self._now()), signal_id, origin, o.get("reason") or ""))

    # ------------------------------------------------------------------ orders
    async def place_request(self, req, origin: str = "manual", manual: bool = True,
                            signal_id: int | None = None) -> dict:
        if not self.s.enabled:
            raise Refused(OFF_TEXT)
        async with self._order_lock:
            broker = self.get_broker()
            try:
                m = await self.fresh_market(req.ticker)
            except DataError as exc:
                raise Refused(f"Couldn't get a fresh price from Kalshi ({exc}) - try again in a moment.") from exc
            st = await self.risk_state()
            verdict = check_order(req, m, self.s, st, self._now(), manual)
            if not verdict.allowed:
                raise Refused(verdict.reason, verdict)
            if not req.client_order_id:
                req.client_order_id = f"nt-pm-{uuid.uuid4().hex[:16]}"
            order = await broker.place(req, m)
            if broker.kind == "alpaca":
                self._mirror(order, origin, signal_id)
            else:
                self.ctx.db.execute("UPDATE pm_orders SET origin = ?, signal_id = ?, client_order_id = ? WHERE book = ? "
                                    "AND broker_order_id = ?", (origin, signal_id, req.client_order_id, broker.kind,
                                                                order["id"]))
            self.cache = {}
            log.info("Prediction paper order (%s): %s %d %s %s at $%.2f -> %s", broker.label, req.side, req.qty,
                     req.outcome.upper(), req.ticker, req.limit_price, order.get("status"))
        self._publish("order", ticker=req.ticker)
        return {"order": order, "checks": verdict.as_dict(), "desk": broker.label, "market": m.as_dict()}

    async def place(self, body: dict) -> dict:
        """An order from the ticket (placed by hand)."""
        req = make_request(body.get("ticker"), body.get("side", "buy"), body.get("outcome"), body.get("qty"),
                           body.get("limit_price"), body.get("time_in_force", "day"),
                           expires_at=parse_iso(body["expires_at"]) if body.get("expires_at") else None,
                           order_type=body.get("type", "limit"), notional=body.get("notional"))
        return await self.place_request(req, origin="manual", manual=True)

    async def sell(self, ticker: str, qty=None, limit_price=None, time_in_force: str = "day") -> dict:
        """Sell to close what you hold (all of it by default, at the best bid by default)."""
        if not self.s.enabled:
            raise Refused(OFF_TEXT)
        st = await self.account_state(force=True)
        pos = next((p for p in st["positions"] if p["ticker"] == str(ticker).upper() and p["qty"]), None)
        if pos is None:
            raise Refused("You don't hold anything on this market.")
        if limit_price in (None, ""):
            m = await self.fresh_market(pos["ticker"])
            limit_price = m.bid(pos["outcome"])
            if limit_price is None:
                raise Refused(f"Nobody is buying {side_name(pos['outcome'])} right now, so it can't be sold yet.")
        req = make_request(pos["ticker"], "sell", pos["outcome"], int(pos["qty"]) if qty in (None, "") else qty,
                           limit_price, time_in_force)
        return await self.place_request(req, origin="manual", manual=True)

    async def cancel(self, order_id: str) -> None:
        broker = self.get_broker()
        await broker.cancel(order_id)
        if broker.kind == "alpaca":
            self.ctx.db.execute("UPDATE pm_orders SET status = 'pending_cancel', updated_at = ? WHERE book = 'alpaca' "
                                "AND broker_order_id = ?", (iso(self._now()), order_id))
        self.cache = {}
        self._publish("order")

    async def preview(self, body: dict) -> dict:
        """What an order from the ticket would cost and win, and every check it would face."""
        try:
            req = make_request(body.get("ticker"), body.get("side", "buy"), body.get("outcome"), body.get("qty"),
                               body.get("limit_price"), body.get("time_in_force", "day"),
                               expires_at=parse_iso(body["expires_at"]) if body.get("expires_at") else None)
        except OrderRejected as exc:
            return {"ok": False, "reason": str(exc), "checks": [], "ticket": None}
        try:
            m = await self.fresh_market(req.ticker)
        except DataError as exc:
            return {"ok": False, "reason": f"Couldn't get a fresh price from Kalshi ({exc}).", "checks": [],
                    "ticket": None}
        st = await self.risk_state()
        verdict = check_order(req, m, self.s, st, self._now(), manual=True)
        if req.is_buy:
            ask = m.ask(req.outcome)
            math = ticket(req.qty, req.limit_price, req.outcome)
            if ask is not None and req.limit_price >= ask:
                math["fills_at"] = ask
                math.update({k: v for k, v in ticket(req.qty, ask, req.outcome).items() if k != "price"})
                fill = f"Fills now at ${ask:.2f} (the lowest ask)."
            else:
                fill = (f"Waits until someone sells {side_name(req.outcome)} at ${req.limit_price:.2f} or less"
                        + (f" (now ${ask:.2f})." if ask is not None else "."))
        else:
            bid = m.bid(req.outcome)
            held = st.held.get(req.ticker) or {}
            pos = next((p for p in self.cache.get("positions") or [] if p["ticker"] == req.ticker), None)
            cost = (pos["cost"] * req.qty / pos["qty"]) if pos and pos["qty"] else 0.0
            px = bid if bid is not None and req.limit_price <= bid else req.limit_price
            math = sale(req.qty, px, cost)
            fill = (f"Fills now at ${bid:.2f} (the highest bid)." if bid is not None and req.limit_price <= bid else
                    f"Waits until someone buys at ${req.limit_price:.2f} or more.")
            math["held"] = held.get("qty", 0)
        auto_stops = [c.as_dict() for c in verdict.review_failures]
        return {"ok": verdict.allowed, "reason": verdict.reason, "checks": verdict.as_dict()["checks"],
                "review_warnings": auto_stops, "ticket": math, "fill": fill, "market": m.as_dict()}

    # ------------------------------------------------------------------ settlements and resolutions
    async def settle_tick(self) -> dict:
        out = {"settlements": 0, "resolved": 0}
        broker = self.get_broker()
        if broker.kind == "alpaca":
            out["settlements"] = await self._alpaca_settlements(broker)
        out["resolved"] = await self.resolve_signals()
        self.last["settle"] = iso(self._now())
        if any(out.values()):
            self._publish("settle", **out)
        return out

    async def _alpaca_settlements(self, broker) -> int:
        """Payouts show up as non-trade account activities (not fills) and can take up to 24 h in paper."""
        db = self.ctx.db
        known = {r["ticker"]: r["outcome"] for r in db.query(
            "SELECT ticker, outcome FROM pm_orders WHERE book = 'alpaca' AND side = 'buy' ORDER BY id")}
        if not known:
            return 0
        after = db.kv_get("pm_alpaca_activities_after") or iso(self._now() - timedelta(days=30))
        acts = await broker.activities(after=after)
        n = 0
        for a in acts:
            if a["ticker"] not in known:
                continue
            if db.query_one("SELECT id FROM pm_settlements WHERE book = 'alpaca' AND ref = ?", (a["id"],)):
                continue
            qty = abs(a["qty"] or 0)
            payout = a["net_amount"] if a["net_amount"] is not None else round(qty * (a["per_share"] or 0), 2)
            outcome = known[a["ticker"]]
            cost = round(self._avg_cost("alpaca", a["ticker"], outcome) * qty, 2)
            m = self.index.get(a["ticker"])
            db.insert("pm_settlements", {
                "book": "alpaca", "ticker": a["ticker"], "outcome": outcome, "qty": qty,
                "payout_per_contract": round(payout / qty, 4) if qty else None, "payout": payout, "cost": cost,
                "pnl": round(payout - cost, 2), "result": m.result if m else "", "source": "alpaca activity",
                "settled_at": iso(a["date"]) if a["date"] else iso(self._now()), "ref": a["id"],
                "note": a["description"][:200]})
            n += 1
        db.kv_set("pm_alpaca_activities_after", iso(self._now() - timedelta(days=2)))
        return n

    async def resolve_signals(self) -> int:
        """Score the AI's readings whose markets have resolved (Brier score of the AI and of the market)."""
        db = self.ctx.db
        now = self._now()
        tickers = []
        for r in db.query("SELECT DISTINCT ticker FROM pm_signals WHERE status = 'open'"):
            m = self.index.get(r["ticker"])
            if m is None or m.close_time is None or m.close_time <= now or not m.is_open:
                tickers.append(r["ticker"])
        if not tickers:
            return 0
        found = await self.kalshi.markets_by_ticker(tickers[:RESOLVE_PER_RUN])
        self.index.update_quotes(found)
        n = 0
        for ticker, m in found.items():
            value = yes_value(m)
            if m.result == "void" and m.is_settled:
                db.execute("UPDATE pm_signals SET status = 'void', result = 'void', resolved_at = ? WHERE ticker = ? "
                           "AND status = 'open'", (iso(now), ticker))
                continue
            if value is None:
                continue
            for r in db.query("SELECT id, ai_prob, market_prob FROM pm_signals WHERE ticker = ? AND status = 'open'",
                              (ticker,)):
                db.update("pm_signals", r["id"], {
                    "status": "resolved", "result": m.result, "outcome_value": value, "resolved_at": iso(now),
                    "brier_ai": scoreboard.brier(r["ai_prob"], value) if r["ai_prob"] is not None else None,
                    "brier_market": scoreboard.brier(r["market_prob"], value) if r["market_prob"] is not None else None})
                n += 1
        if n:
            self._auto = (-1e9, (False, ""))
        return n

    # ------------------------------------------------------------------ news -> markets
    def offer_news(self, item) -> None:
        """Called by the pipeline for every story it saw (in the event loop; never blocks)."""
        if not self.s.enabled:
            return
        title = str(getattr(item, "title", "") or "").strip()
        if not title:
            return
        self.news.append(NewsJob(news_id=getattr(item, "db_id", None), title=title[:500],
                                 body=str(getattr(item, "body", "") or "")[:3000],
                                 source=str(getattr(item, "source_name", "") or ""),
                                 kind=str(getattr(item, "kind", "text") or "text"), url=str(getattr(item, "url", "") or "")))
        self._wake["news"].set()

    async def news_step(self) -> int:
        n = 0
        while self.news:
            job = self.news.popleft()
            await self.match_news(job)
            n += 1
        return n

    async def match_news(self, job: NewsJob) -> list[dict]:
        if self.matcher.version != self.index.version:
            await asyncio.to_thread(self.matcher.rebuild, list(self.index.markets.values()), self.index.version)
        found = await asyncio.to_thread(self.matcher.match, job.title, job.body)
        if not found:
            return []
        now = iso(self._now())
        rows = []
        for f in found:
            m = self.index.markets.get(f.ticker)
            if m is None:
                continue
            row = {"created_at": now, "news_id": job.news_id, "news_title": job.title[:300], "news_source": job.source,
                   "news_kind": job.kind, "news_url": job.url, "ticker": f.ticker, "event_ticker": f.event_ticker,
                   "market_title": m.question()[:300], "score": round(f.score, 3), "why": f.why[:300],
                   "yes_price": m.yes_ask if m.yes_ask is not None else m.implied_probability}
            row["id"] = self.ctx.db.insert("pm_news_matches", row)
            rows.append(row)
            self._queue_ai(job, m)
        self._publish("matches", news_id=job.news_id, count=len(rows))
        return rows

    def _queue_ai(self, job: NewsJob, m: Market) -> None:
        mode, _why = self.effective_mode()
        if mode == "off" or not self.ai_status()["available"]:
            return
        key = (" ".join(sorted(set(tokens(job.title))))[:200], m.ticker)
        if key in self._asked:
            return
        if len(self.ai_jobs) >= AI_QUEUE_MAX:
            self.ai_stats["dropped"] += 1
        self._asked.add(key)
        if len(self._asked) > 5000:
            self._asked.clear()
        self.ai_jobs.append(AIJob(job, m.ticker))
        self._wake["ai"].set()

    # ------------------------------------------------------------------ Pro AI's probability
    def _pro(self):
        return self.ctx.service("pro_ai")

    def ai_status(self) -> dict:
        pro = self._pro()
        if pro is None or not getattr(pro.settings, "enabled", False):
            return {"available": False, "why": NEEDS_PRO}
        if not getattr(pro, "ready", False) or getattr(pro, "engine", None) is None:
            return {"available": False, "why": f"Pro AI isn't running right now ({pro.message}) - probability "
                                               "signals wait for it."}
        if self.s.mode == "off":
            return {"available": False, "why": "AI signals are off (Settings -> Prediction markets -> AI signals)."}
        return {"available": True, "why": ""}

    def auto_status(self) -> tuple[bool, str]:
        at, value = self._auto
        if self._mono() - at < 60:
            return value
        rows = self.ctx.db.query("SELECT * FROM pm_signals WHERE kind = 'signal'")
        value = scoreboard.auto_unlocked(scoreboard.summarize(rows))
        self._auto = (self._mono(), value)
        return value

    def effective_mode(self) -> tuple[str, str]:
        """The AI-signal mode in force: "auto" stays "review" until the scoreboard unlocks it."""
        mode = self.s.mode
        if mode == "auto":
            ok, why = self.auto_status()
            if not ok:
                return "review", why
        return mode, ""

    async def ai_step(self) -> int:
        n = 0
        while self.ai_jobs:
            done = await self.ai_once()
            if done is None:
                break
            n += 1
        return n

    async def ai_once(self) -> dict | None:
        """Ask Pro AI about the oldest waiting match. None when nothing was asked (nothing waiting, or not now)."""
        if not self.ai_jobs:
            return None
        if not self.ai_status()["available"]:
            self.ai_stats["dropped"] += len(self.ai_jobs)
            self.ai_jobs.clear()
            return None
        pro = self._pro()
        if hasattr(pro, "live_waiting") and pro.live_waiting():
            return None  # live stock news goes first
        now_m = self._mono()
        while self._ai_times and now_m - self._ai_times[0] > 3600:
            self._ai_times.popleft()
        if len(self._ai_times) >= self.s.max_ai_questions_per_hour:
            return None
        job = self.ai_jobs.popleft()
        if now_m - job.queued_at > AI_MAX_WAIT:
            self.ai_stats["dropped"] += 1
            return {"skipped": "too old"}
        try:
            m = await self.fresh_market(job.ticker)
        except DataError:
            self.ai_stats["dropped"] += 1
            return {"skipped": "no price"}
        if not m.is_open or (m.close_time and m.close_time - self._now() <= timedelta(
                minutes=float(self.s.no_trade_minutes_before_close))) or (m.yes_ask is None and m.no_ask is None):
            return {"skipped": "closed or no price"}
        self._ai_times.append(now_m)
        self.ai_stats["asked"] += 1
        started = time.monotonic()
        try:
            res = await pro.engine.ask_json(AI.SYSTEM, AI.user_message(m, job.news.title, job.news.body,
                                                                       job.news.source, self._now()),
                                            AI.schema(), name="market_probability", max_tokens=AI.MAX_TOKENS,
                                            timeout_s=AI_TIMEOUT)
            if res.truncated:
                raise AI.BadAnswer("the answer was cut off")
            answer = AI.parse_answer(res.text)
        except (ChatError, AI.BadAnswer) as exc:
            self.ai_stats["failed"] += 1
            log.info("Prediction markets: Pro AI couldn't read %s for %s: %s", job.ticker, job.news.title[:60], exc)
            return {"failed": str(exc)}
        latency = int((time.monotonic() - started) * 1000)
        return await self.record_reading(job.news, m, answer, latency, getattr(pro, "model_key", ""))

    async def record_reading(self, news: NewsJob, m: Market, answer: dict, latency_ms: int = 0,
                             model: str = "") -> dict:
        s = self.s
        p = answer["probability"]
        e = AI.edge(p, m)
        signal = (e["edge_points"] is not None and e["edge_points"] >= s.min_edge_points
                  and answer["confidence"] >= s.min_ai_confidence)
        mode, mode_why = self.effective_mode()
        if not signal:
            edge_text = "no price to buy" if e["edge_points"] is None else f"edge {e['edge_points']:+.1f} points"
            action, reason = "none", (f"{AI.headline(p, m.implied_probability)}: {edge_text} after fees (a signal "
                                      f"needs {s.min_edge_points:g}+ and confidence {s.min_ai_confidence}+)")
        else:
            action = {"watch": "watch", "review": "review", "auto": "auto"}.get(mode, "watch")
            reason = (f"{AI.headline(p, m.implied_probability)}: buy {side_name(e['side'])} at ${e['price']:.2f}, edge "
                      f"{e['edge_points']:+.1f} points after fees")
            if mode_why and s.mode == "auto":
                reason += f". {mode_why}"
        row = {"created_at": iso(self._now()), "kind": "signal" if signal else "reading", "news_id": news.news_id,
               "news_title": news.title[:300], "news_source": news.source, "ticker": m.ticker,
               "event_ticker": m.event_ticker, "category": m.category, "market_title": m.question()[:300],
               "ai_prob": p, "ai_confidence": answer["confidence"], "reasoning": answer["reasoning"],
               "bull_case": answer["bull_case"], "bear_case": answer["bear_case"],
               "market_prob": m.implied_probability, "yes_bid": m.yes_bid, "yes_ask": m.yes_ask, "no_bid": m.no_bid,
               "no_ask": m.no_ask, "side": e["side"], "edge_points": e["edge_points"], "action": action,
               "action_reason": reason[:500], "review_status": "pending" if action == "review" else None,
               "model": model, "latency_ms": latency_ms, "status": "open"}
        row["id"] = self.ctx.db.insert("pm_signals", row)
        if signal:
            self.ai_stats["signals"] += 1
            if action == "review":
                await self._alert("manual_review", f"Prediction signal: {side_name(e['side'])} on {m.ticker}",
                                  f"{reason}. Approve it on the Predictions (paper) tab.", "info")
            elif action == "auto":
                await self._auto_trade(row, m)
        self._publish("signal", id=row["id"], kind=row["kind"])
        return row

    def _size(self, price: float, st: RiskState) -> int:
        budget = min(self.s.max_per_trade_usd, self.s.max_total_exposure_usd - st.exposure, st.cash)
        return max(0, int(budget // (price + FEE)))

    async def _signal_order(self, row: dict, manual: bool) -> dict:
        m = await self.fresh_market(row["ticker"])
        side = row["side"]
        ask = m.ask(side)
        if ask is None:
            raise Refused(f"Nobody is selling {side_name(side)} right now.")
        fresh = AI.edge(row["ai_prob"], m)
        now_edge = fresh["yes_edge"] if side == "yes" else fresh["no_edge"]
        if now_edge is not None and now_edge < 0:
            raise Refused(f"The price moved: at ${ask:.2f} the AI's edge is gone ({now_edge:+.1f} points). "
                          "Dismiss this signal or wait.")
        qty = self._size(ask, await self.risk_state())
        if qty < 1:
            raise Refused("Your prediction limits (per trade, total exposure or cash) leave no room for even one "
                          "contract.")
        req = make_request(row["ticker"], "buy", side, qty, ask, "ioc")
        return await self.place_request(req, origin="approved" if manual else "auto", manual=manual,
                                        signal_id=row["id"])

    async def _auto_trade(self, row: dict, m: Market) -> None:
        try:
            out = await self._signal_order(row, manual=False)
        except (Refused, OrderRejected) as exc:
            self.ctx.db.update("pm_signals", row["id"], {"action": "blocked",
                                                         "action_reason": f"{row['action_reason']}. Not traded: {exc}"[:500]})
            return
        except DataError as exc:
            self.ctx.db.update("pm_signals", row["id"], {"action": "blocked", "action_reason": f"No price: {exc}"[:500]})
            return
        o = out["order"]
        self.ctx.db.update("pm_signals", row["id"], {"action": "bought", "order_id": self._order_db_id(o["id"])})
        await self._alert("trade_placed", f"Prediction paper buy: {side_name(row['side'])} on {row['ticker']}",
                          f"{o.get('filled_qty') or o.get('qty'):g} contracts - automatic, paper only. "
                          f"{row['action_reason']}")

    def _order_db_id(self, broker_order_id: str) -> int | None:
        r = self.ctx.db.query_one("SELECT id FROM pm_orders WHERE broker_order_id = ?", (broker_order_id,))
        return r["id"] if r else None

    async def approve(self, signal_id: int) -> dict:
        row = self.ctx.db.query_one("SELECT * FROM pm_signals WHERE id = ?", (signal_id,))
        if row is None or row["kind"] != "signal":
            raise Refused("No such signal.")
        if row["review_status"] not in ("pending", None) or row["action"] in ("bought",):
            raise Refused("This signal was already handled.")
        out = await self._signal_order(row, manual=True)
        self.ctx.db.update("pm_signals", signal_id, {"review_status": "approved", "action": "bought",
                                                     "order_id": self._order_db_id(out["order"]["id"])})
        self._publish("signal", id=signal_id)
        return out

    def dismiss(self, signal_id: int) -> None:
        row = self.ctx.db.query_one("SELECT * FROM pm_signals WHERE id = ?", (signal_id,))
        if row is None:
            raise Refused("No such signal.")
        self.ctx.db.update("pm_signals", signal_id, {"review_status": "dismissed"})
        self._publish("signal", id=signal_id)

    # ------------------------------------------------------------------ Polymarket (read-only reference)
    async def poly_similar(self, m: Market) -> dict | None:
        at, rows = self._poly
        if self._mono() - at > POLY_EVERY:
            try:
                rows = await self.poly.top_markets(200)
            except DataError:
                rows = rows or []
            self._poly = (self._mono(), rows)
        mine = set(tokens(m.question() + " " + m.event_title))
        best, best_score = None, 0.0
        for p in rows:
            theirs = set(tokens(p.question + " " + p.event_title))
            shared = mine & theirs
            if len(shared) < 2:
                continue
            score = len(shared) / math.sqrt(len(mine) * len(theirs))
            if score > best_score:
                best, best_score = p, score
        if best is None or best_score < 0.35:
            return None
        return {**best.as_dict(), "similarity": round(best_score, 2)}

    # ------------------------------------------------------------------ watchlist
    def watch(self, ticker: str, on: bool = True) -> None:
        t = str(ticker or "").strip().upper()
        if not TICKER_RE.match(t):
            raise Refused("That isn't a market ticker.")
        if on:
            self.ctx.db.execute("INSERT OR IGNORE INTO pm_watchlist (ticker, added_at) VALUES (?, ?)",
                                (t, iso(self._now())))
        else:
            self.ctx.db.execute("DELETE FROM pm_watchlist WHERE ticker = ?", (t,))
        self._publish("watchlist")

    def watchlist(self) -> list[dict]:
        out = []
        for r in self.ctx.db.query("SELECT * FROM pm_watchlist ORDER BY added_at DESC"):
            m = self.index.get(r["ticker"])
            out.append({"ticker": r["ticker"], "added_at": r["added_at"], "market": m.as_dict() if m else None})
        return out

    # ------------------------------------------------------------------ for the screen
    def _state(self) -> tuple[str, str, str]:
        s = self.s
        if not s.enabled:
            return "off", "off", OFF_TEXT
        desk = "your Alpaca paper account" if self.desk_kind() == "alpaca" else "the built-in prediction paper desk"
        if self.ctx.state.live_armed:
            return "live", "warn", "Prediction markets: LIVE mode is on - prediction orders are off (paper only)"
        if self.ctx.state.kill_engaged:
            return "killed", "warn", "Prediction markets: kill switch on - no new paper buys"
        err = next(iter(self.errors.values()), None) or (self.index.last_refresh or {}).get("error")
        if err:
            return "problem", "warn", f"Prediction markets: {err}"
        n = len(self.index.markets)
        return "watching", "ok", f"Prediction markets (PAPER): {n:,} open markets · orders go to {desk}"

    def _status(self) -> None:
        state, level, text = self._state()
        self.ctx.state.set_status("predictions", level, text, name="Prediction markets")

    def summary(self) -> dict:
        state, level, text = self._state()
        mode, why = self.effective_mode()
        kind = self.desk_kind()
        return {"enabled": self.s.enabled, "state": state, "level": level, "text": text, "desk": kind,
                "desk_label": "Alpaca paper account" if kind == "alpaca" else "Built-in prediction paper desk",
                "mode": mode, "mode_setting": self.s.mode, "mode_note": why, "markets": len(self.index.markets),
                "open": len([p for p in self.cache.get("positions") or [] if p.get("qty")]),
                "live": self.ctx.state.live_armed}

    def _position_rows(self, positions: list[dict]) -> list[dict]:
        out = []
        for p in positions:
            if not p.get("qty"):
                continue
            m = self.index.get(p["ticker"])
            bid = m.bid(p["outcome"]) if m else None
            value = round(p["qty"] * bid - FEE * p["qty"], 2) if bid is not None else None
            cost = round(float(p["cost"] or 0), 2)
            settled = m is not None and m.is_settled
            out.append({**p, "question": m.question() if m else p["ticker"], "category": m.category if m else "",
                        "bid": bid, "ask": m.ask(p["outcome"]) if m else None, "value": value, "cost": cost,
                        "pnl": round(value - cost, 2) if value is not None else None,
                        "pnl_pct": round((value - cost) / cost * 100, 1) if value is not None and cost else None,
                        "close_time": iso(m.close_time) if m and m.close_time else None,
                        "result": m.result if settled else "",
                        "pays": m.payout(p["outcome"]) if settled else None,
                        "quote_at": iso(m.updated_at) if m and m.updated_at else None})
        return out

    async def portfolio(self) -> dict:
        if not self.s.enabled:
            return {"enabled": False}
        st = await self.account_state()
        book = self.broker.kind
        db = self.ctx.db
        positions = self._position_rows(st["positions"])
        orders = db.query("SELECT * FROM pm_orders WHERE book = ? ORDER BY id DESC LIMIT 60", (book,))
        for o in orders:
            m = self.index.get(o["ticker"])
            o["question"] = m.question() if m else o["ticker"]
            o["is_open"] = o["status"] in OPEN_ORDER_STATES
        settled = db.query("SELECT s.*, m.title AS market_title, m.category AS category FROM pm_settlements s LEFT JOIN "
                           "pm_markets m ON m.ticker = s.ticker WHERE s.book = ? ORDER BY s.id DESC LIMIT 60", (book,))
        realized_rows = db.query(
            "SELECT o.realized_pnl AS pnl, m.category AS category FROM pm_orders o LEFT JOIN pm_markets m ON "
            "m.ticker = o.ticker WHERE o.book = ? AND o.side = 'sell' AND o.realized_pnl IS NOT NULL", (book,))
        realized_rows += [{"pnl": r["pnl"], "category": r["category"]} for r in db.query(
            "SELECT s.pnl, m.category FROM pm_settlements s LEFT JOIN pm_markets m ON m.ticker = s.ticker WHERE "
            "s.book = ?", (book,))]
        value = sum(p["value"] for p in positions if p["value"] is not None)
        cost = sum(p["cost"] for p in positions)
        acct = st["account"]
        return {"enabled": True, "desk": book, "desk_label": self.broker.label, "account": acct,
                "positions": positions, "open_orders": [o for o in orders if o["is_open"]],
                "orders": orders, "settled": settled,
                "totals": {"value": round(value, 2), "cost": round(cost, 2), "unrealized": round(value - cost, 2),
                           "realized": round(sum(float(r["pnl"] or 0) for r in realized_rows), 2),
                           "exposure": round(cost + sum(float(o["qty"] or 0) * float(o["limit_price"] or 0)
                                                        for o in orders if o["is_open"] and o["side"] == "buy"), 2)},
                "by_category": scoreboard.realized_by_category(realized_rows),
                "reset_phrase": RESET_PHRASE if book == "simulator" else None}

    def signals(self, kind: str = "signal", limit: int = 60) -> list[dict]:
        where = "" if kind == "all" else "WHERE kind = ?"
        params = () if kind == "all" else (kind,)
        rows = self.ctx.db.query(f"SELECT * FROM pm_signals {where} ORDER BY id DESC LIMIT ?", (*params, limit))
        for r in rows:
            r["headline"] = AI.headline(r["ai_prob"], r["market_prob"]) if r["ai_prob"] is not None else ""
        return rows

    def scoreboard(self) -> dict:
        db = self.ctx.db
        rows = db.query("SELECT * FROM pm_signals")
        sig = scoreboard.summarize([r for r in rows if r["kind"] == "signal"])
        unlocked, why = scoreboard.auto_unlocked(sig)
        return {"signals": sig, "readings": scoreboard.summarize(rows), "auto_unlocked": unlocked, "auto_why": why,
                "needed": scoreboard.AUTO_MIN_RESOLVED}

    def news_matches(self, limit: int = 30, ticker: str = "") -> list[dict]:
        """The latest stories with the markets they may move (newest first)."""
        db = self.ctx.db
        if ticker:
            m = self.index.get(ticker)
            rows = db.query("SELECT * FROM pm_news_matches WHERE ticker = ? OR event_ticker = ? ORDER BY id DESC "
                            "LIMIT ?", (ticker, m.event_ticker if m else ticker, limit))
            return rows
        rows = db.query("SELECT * FROM pm_news_matches ORDER BY id DESC LIMIT ?", (limit * 5,))
        out: dict = {}
        for r in rows:
            key = r["news_id"] or r["news_title"]
            item = out.setdefault(key, {"news_id": r["news_id"], "news_title": r["news_title"],
                                        "news_source": r["news_source"], "news_kind": r["news_kind"],
                                        "news_url": r["news_url"], "created_at": r["created_at"], "markets": []})
            item["markets"].append({k: r[k] for k in ("ticker", "event_ticker", "market_title", "score", "why",
                                                      "yes_price")})
        for item in out.values():
            item["markets"].sort(key=lambda x: -(x["score"] or 0))
        return list(out.values())[:limit]

    async def market_card(self, ticker: str) -> dict:
        t = str(ticker or "").strip().upper()
        if not TICKER_RE.match(t):
            raise Refused("That isn't a market ticker.")
        self.viewed[t] = self._mono()
        stale = False
        try:
            m = await self.fresh_market(t)
        except DataError:
            m = self.index.get(t)
            if m is None:
                raise
            stale = True
        book = None
        with contextlib.suppress(DataError):
            book = (await self.kalshi.orderbook(t, depth=5)).top(5)
        poly = None
        if self.s.polymarket_reference:
            with contextlib.suppress(Exception):
                poly = await self.poly_similar(m)
        positions = [p for p in self._position_rows(self.cache.get("positions") or []) if p["ticker"] == t]
        orders = [o for o in self.cache.get("orders") or [] if o.get("ticker") == t]
        watched = bool(self.ctx.db.query_one("SELECT 1 FROM pm_watchlist WHERE ticker = ?", (t,)))
        sigs = self.ctx.db.query("SELECT * FROM pm_signals WHERE ticker = ? ORDER BY id DESC LIMIT 10", (t,))
        for r in sigs:
            r["headline"] = AI.headline(r["ai_prob"], r["market_prob"]) if r["ai_prob"] is not None else ""
        ev = self.index.events.get(m.event_ticker) or {}
        return {"market": m.as_dict(), "stale": stale, "orderbook": book, "news": self.news_matches(15, t),
                "polymarket": poly, "positions": positions, "orders": orders, "watched": watched, "signals": sigs,
                "event": {"title": ev.get("title") or m.event_title, "sub_title": ev.get("sub_title", ""),
                          "category": ev.get("category") or m.category},
                "other_side": {o: m.ask(o) for o in ("yes", "no")}, "fee": FEE}

    async def overview(self) -> dict:
        s = self.s
        out = {"summary": self.summary(), "ai": self.ai_status(), "ai_stats": self.ai_stats,
               "categories": self.index.categories(), "chosen": list(s.categories), "index": self.index.summary(),
               "errors": self.errors, "last": self.last, "settings": json.loads(s.model_dump_json()),
               "watchlist": self.watchlist(), "auto_needed": scoreboard.AUTO_MIN_RESOLVED}
        if s.enabled:
            try:
                out["portfolio"] = await self.portfolio()
            except (DataError, OrderRejected) as exc:
                out["portfolio"] = {"enabled": True, "error": str(exc)}
        out["signals"] = self.signals("signal", 40)
        out["readings"] = self.signals("reading", 20)
        return out

    def reset_desk(self, phrase: str) -> dict:
        broker = self.get_broker()
        if broker.kind != "simulator":
            raise Refused("Only the built-in prediction paper desk can be reset (your Alpaca paper account is reset "
                          "in Alpaca's dashboard).")
        acct = broker.reset(phrase, self.s.sim_starting_cash)
        self.cache = {}
        self._publish("desk")
        return acct

