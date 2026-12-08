"""The Trader service: keeps Alpaca account state fresh, turns signals into bracket orders through the
risk checks, tracks order fills, and owns the kill switch.

Before a news signal is acted on it is checked against its chart (chart/service.py, Settings -> Charts): the chart
can nudge the confidence, or send a would-be trade to manual review like the "don't chase" check. It never blocks or
delays a sell of a stock you hold, and approving a signal by hand skips it. The chart is waited for before the trade
lock is taken, so a slow chart never holds up other trades or the kill switch.

Crypto (Settings -> Crypto, paper only): a buy is a dollar amount at market, 24/7. Alpaca has no bracket orders for
crypto, so each buy gets an exit plan - a safety stop held at Alpaca and a take-profit watched while the app runs
(crypto_exits.py). Crypto is never shorted: bearish news on a coin you don't hold is ignored, and selling one you hold
cancels its safety stop first.

Where trades go (Settings -> Trading): your Alpaca paper account, or the built-in simulator (sim_broker.py: fake
money, free prices, no account) - "auto" picks the simulator when there are no Alpaca keys. Real-money (live) trading
always uses Alpaca. Each decision is written down as it is made (trail.py) for the "Why did it trade?" card.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import time
import uuid
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from typing import Any

from ..context import AppContext
from ..db import iso, parse_iso
from ..performance.prices import directional_return, price_at
from ..performance.speed import signal_speed
from . import crypto, crypto_exits, live_guard
from .fake_broker import FakeBroker
from .pnl import realized_pnl
from .risk import (
    AccountSnapshot,
    AssetInfo,
    PositionInfo,
    RiskContext,
    chase_check,
    check_crypto_entry,
    check_entry,
    check_exit,
    freshness_check,
)
from .trail import CRYPTO_CHECKS, EXIT_CHECKS, INFO, PASS, REVIEW, STOCK_CHECKS, STOP, Trail

log = logging.getLogger(__name__)

OPEN_STATUSES = {"new", "accepted", "pending_new", "held", "partially_filled", "accepted_for_bidding",
                 "pending_replace", "replaced", "calculated"}
CHASE_LOOKBACK = timedelta(minutes=60)  # "since the news" looks back at most this far
SIGNAL_INTENTS = ("open_long", "open_short", "close_long", "close_short")
UPDATE_HOLD = "NewsTrader is restarting to install an update - no new orders until it's back (about a minute)."
KILLED = "Kill switch is engaged - re-arm trading to resume."
NO_CRYPTO_SHORT = "Bearish news on crypto you don't hold is ignored - crypto can't be shorted."
SIM_BOOK = "simulated"  # orders.mode of the built-in simulator's orders (Alpaca's are "paper" or "live")
SIM_RESET_PHRASE = "RESET"  # typed to confirm Settings -> Trading -> Reset simulator
# what the built-in simulator can't do (it has no Alpaca account behind it) - shown in Settings -> Trading
NEEDS_ALPACA = [
    "the real-time Benzinga news feed (Alpaca news) - every other news source and live TV still work",
    "downloading news history (the price model's training data, and Pro AI's Label old news)",
    "training the price model (Backtest -> Local ML model)",
    "backtests on historical news",
    "crypto",
]


def decide_action(direction: str, confidence: int, trading, holding_long: bool) -> tuple[str, str]:
    """What a signal should do, before risk checks. Returns (action, reason).

    action: buy | short | sell | review | ignore
    """
    if direction not in ("bullish", "bearish"):
        return "ignore", "Neutral signal - no trade."
    if confidence < trading.review_threshold:
        return "ignore", f"Confidence {confidence} is below the review threshold ({trading.review_threshold})."
    if confidence < trading.buy_threshold:
        return "review", (f"Confidence {confidence} is in the manual-review band "
                          f"({trading.review_threshold}-{trading.buy_threshold - 1}).")
    if direction == "bullish":
        return "buy", f"Bullish with confidence {confidence} (buy threshold {trading.buy_threshold})."
    if holding_long:
        if trading.sell_on_bearish:
            return "sell", f"Bearish with confidence {confidence} and you hold it."
        return "ignore", "Bearish and you hold it, but sell-on-bearish is off."
    if trading.allow_shorting:
        return "short", f"Bearish with confidence {confidence}; shorting is on."
    return "ignore", "Bearish, but you don't hold it and shorting is off."


class Trader:
    name = "trader"

    def __init__(self, ctx: AppContext, broker_factory=None):
        self.ctx = ctx
        self.broker: Any = None
        self._factory = broker_factory or self._default_factory
        self._lock = asyncio.Lock()
        self._tasks: list[asyncio.Task] = []
        self._stream_task: asyncio.Task | None = None
        self._stream: Any = None
        self.account: dict | None = None
        self.clock: dict | None = None
        self.positions: list[dict] = []
        self.open_orders: list[dict] = []
        self._clock_at = 0.0
        self._orders_synced_at = 0.0
        self._snapshot_at = 0.0
        self._asset_cache: dict[str, tuple[float, dict | None]] = {}
        self.last_error: str | None = None
        self._held_for_update = False

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        await self.connect()
        self._tasks.append(asyncio.create_task(self._poll_loop(), name="trader-poll"))
        loop = asyncio.get_running_loop()
        seen = {"broker": self.ctx.config.settings.trading.broker}

        def on_settings(settings) -> None:  # called from whichever thread saved the settings
            if self.broker_kind == "simulator" and hasattr(self.broker, "slippage"):
                self.broker.slippage = max(0.0, float(settings.trading.sim_slippage_pct)) / 100
            if settings.trading.broker != seen["broker"]:
                seen["broker"] = settings.trading.broker
                if not loop.is_closed():
                    loop.call_soon_threadsafe(self._schedule_switch)

        self.ctx.config.on_change(on_settings)

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        self._tasks.clear()
        await self._stop_stream()

    @property
    def busy(self) -> bool:
        """True while a trade is being decided or an order placed (Update now waits for this)."""
        return self._lock.locked()

    def hold_for_update(self, on: bool) -> None:
        """No new orders while NewsTrader restarts into an update (the kill switch still works)."""
        self._held_for_update = on
        if on:
            log.warning("No new orders until NewsTrader has restarted into the update")

    async def on_keys_changed(self) -> None:
        await self.connect()

    async def on_mode_changed(self) -> None:
        await self.connect()

    def _schedule_switch(self) -> None:
        self._tasks = [t for t in self._tasks if not t.done()]
        self._tasks.append(asyncio.create_task(self.switch_broker(), name="broker-switch"))

    async def switch_broker(self) -> None:
        """Settings -> Trading -> Where trades go changed: connect to that account (never while an order is being
        placed), then let the services that use its prices and stock list start over."""
        async with self._lock:
            await self.connect()
        log.info("Trades now go to: %s", self._broker_label() if self.broker is not None else "nowhere (not connected)")
        for svc in list(self.ctx.services.values()):
            hook = getattr(svc, "on_broker_changed", None)
            if hook is None or svc is self:
                continue
            try:
                await hook()
            except Exception:
                log.exception("%s couldn't switch to the new trading account", getattr(svc, "name", svc))
        self.ctx.bus.publish("account", self.summary())
        self.ctx.bus.publish("orders_changed", {})

    def _default_factory(self):
        if os.environ.get("NEWSTRADER_FAKE_BROKER") == "1":  # demo / UI testing only - never real orders
            return FakeBroker.demo()
        t = self.ctx.config.settings.trading
        creds = live_guard.credentials_for_mode(self.ctx.state, self.ctx.keys.keys)
        live = self.ctx.state.mode == "live"
        if live or t.broker == "alpaca" or (t.broker == "auto" and creds is not None):
            if creds is None:
                return None
            from .broker import Broker

            return Broker(creds, self.ctx.state, data_feed=t.data_feed)
        # no Alpaca account: the built-in simulator (fake money, free prices) - never real money
        from .sim_broker import SimBroker

        return SimBroker(self.ctx.db, starting_cash=t.sim_starting_cash, slippage_pct=t.sim_slippage_pct)

    def _broker_label(self) -> str:
        if self.broker_kind == "simulator":
            return "Built-in simulator (free Yahoo prices)"
        return f"Alpaca {getattr(self.broker, 'mode', 'paper')}"

    @property
    def broker_kind(self) -> str:
        """"simulator", "alpaca" or "" (not connected) - shown in the header and settings."""
        if self.broker is None:
            return ""
        return getattr(self.broker, "kind", "alpaca")

    @property
    def book(self) -> str:
        """Which account orders are saved under (orders.mode): "paper" / "live" at Alpaca, or "simulated" for the
        built-in simulator - so their profit and loss is never mixed."""
        if self.broker_kind == "simulator":
            return SIM_BOOK
        return getattr(self.broker, "mode", "paper")

    async def connect(self) -> None:
        await self._stop_stream()
        self.account = None
        self.positions = []
        self.open_orders = []
        try:
            self.broker = await asyncio.to_thread(self._factory)
        except Exception as exc:
            self.broker = None
            self.last_error = str(exc)
            self.ctx.state.set_status("alpaca", "error", f"Couldn't connect to the broker: {exc}")
            log.error("Broker connection error: %s", exc)
            return
        if self.broker is None:
            self.ctx.state.set_status("alpaca", "error", "No Alpaca paper keys - add them in Settings -> API keys, or "
                                                         "use the built-in simulator (Settings -> Trading)")
            return
        self.ctx.state.set_status("alpaca", "starting", f"Connecting ({self._broker_label()})...")
        await self.refresh(force=True)
        if self.account is not None:
            self._start_stream()

    # ------------------------------------------------------------------ polling
    async def _poll_loop(self) -> None:
        while True:
            await asyncio.sleep(15)
            if self.broker is None:
                continue
            try:
                await self.refresh()
            except Exception:
                log.debug("refresh failed", exc_info=True)

    async def refresh(self, force: bool = False) -> None:
        b = self.broker
        if b is None:
            return
        try:
            now = time.monotonic()
            account = await asyncio.to_thread(b.account)
            positions = await asyncio.to_thread(b.positions)
            open_orders = await asyncio.to_thread(b.orders, "open")
            if force or now - self._clock_at > 60:
                self.clock = await asyncio.to_thread(b.clock)
                self._clock_at = now
            self.account, self.positions, self.open_orders = account, positions, open_orders
            self.last_error = None
            mkt = "open" if self.clock and self.clock.get("is_open") else "closed"
            self.ctx.state.set_status("alpaca", "ok",
                                      f"{self._broker_label()} {account.get('account_number', '')} - market {mkt}")
            self.ctx.bus.publish("account", self.summary())
            if force or now - self._orders_synced_at > 30:
                self._orders_synced_at = now
                await self.sync_orders()
            if force or now - self._snapshot_at > 300:
                self._snapshot_at = now
                self.ctx.db.execute(
                    "INSERT OR IGNORE INTO equity_snapshots (ts, equity, cash, buying_power, mode) VALUES (?,?,?,?,?)",
                    (iso(), account["equity"], account["cash"], account["buying_power"], self.book))
            await self._check_daily_loss()
        except Exception as exc:
            self.last_error = str(exc)
            self.ctx.state.set_status("alpaca", "error", f"{self._broker_label()} error: {exc}")
            log.warning("Broker refresh failed: %s", exc)

    async def _check_daily_loss(self) -> None:
        if self.account is None or self.ctx.state.halted_today:
            return
        limit = self.ctx.config.settings.risk.daily_loss_limit_usd
        loss = -float(self.account.get("day_pl") or 0)
        if loss >= limit:
            reason = f"Down ${loss:,.2f} today (limit ${limit:,.2f}). No new trades until the next trading day."
            self.ctx.state.halt_for_today(reason)
            log.warning("Daily loss limit hit: %s", reason)
            await self._alert("daily_loss_limit", "Daily loss limit hit - trading stopped", reason, "error")

    def summary(self) -> dict:
        acct = self.account
        sim = self.broker.describe() if self.broker_kind == "simulator" and hasattr(self.broker, "describe") else None
        return {
            "broker_connected": acct is not None,
            "broker_kind": self.broker_kind,
            "broker_label": self._broker_label() if self.broker is not None else "",
            "broker_error": self.last_error,
            "simulator": sim,
            "market": self.clock,
            "account": None if acct is None else {
                "equity": acct["equity"], "day_pl": acct["day_pl"], "day_pl_pct": acct["day_pl_pct"],
                "buying_power": acct["buying_power"], "cash": acct["cash"],
            },
            "positions_count": len([p for p in self.positions if p.get("qty")]),
        }

    # ------------------------------------------------------------------ trade stream (instant fill updates)
    def _start_stream(self) -> None:
        if not hasattr(self.broker, "creds"):
            return  # fake broker
        try:
            from alpaca.trading.stream import TradingStream

            creds = self.broker.creds
            # raw messages: alpaca-py can't read prediction-market (event contract) orders, which the prediction
            # desk follows itself
            self._stream = TradingStream(creds.api_key, creds.secret_key, paper=creds.paper, raw_data=True)

            async def on_update(msg):
                try:
                    from alpaca.trading.models import TradeUpdate

                    from .broker import is_event_contract, order_to_dict

                    data = msg.get("data") if isinstance(msg, dict) else None
                    if not isinstance(data, dict) or is_event_contract(data.get("order")):
                        return
                    await self._upsert_order(order_to_dict(TradeUpdate(**data).order))
                    self.ctx.bus.publish("orders_changed", {})
                except Exception:
                    log.debug("trade update handling failed", exc_info=True)

            self._stream.subscribe_trade_updates(on_update)
            self._stream_task = asyncio.create_task(self._stream._run_forever(), name="alpaca-trade-stream")
        except Exception as exc:
            log.warning("Trade update stream unavailable (polling instead): %s", exc)

    async def _stop_stream(self) -> None:
        if self._stream is not None:
            with contextlib.suppress(Exception):
                await self._stream.stop_ws()
        if self._stream_task is not None:
            self._stream_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._stream_task
        self._stream = None
        self._stream_task = None

    # ------------------------------------------------------------------ orders <-> database
    async def sync_orders(self) -> None:
        if self.broker is None:
            return
        orders = await asyncio.to_thread(self.broker.recent_orders, 7)
        changed = False
        for o in orders:
            changed |= await self._upsert_order(o)
        if changed:
            self.ctx.bus.publish("orders_changed", {})

    async def _upsert_order(self, o: dict, parent_id: str | None = None) -> bool:
        """Insert or update an order (and its bracket legs). Returns True if anything changed."""
        db = self.ctx.db
        row = db.query_one("SELECT * FROM orders WHERE alpaca_order_id = ?", (o["id"],))
        changed = False
        fields = {"status": o.get("status"), "filled_qty": o.get("filled_qty"),
                  "filled_avg_price": o.get("filled_avg_price"), "filled_at": o.get("filled_at"),
                  "updated_at": o.get("updated_at") or iso()}
        if row is None:
            intent = "external"
            if parent_id:
                intent = "take_profit" if o.get("order_type") == "limit" else "stop_loss"
            db.insert("orders", {
                "alpaca_order_id": o["id"], "client_order_id": o.get("client_order_id"), "symbol": o["symbol"],
                "side": o.get("side"), "intent": intent, "qty": o.get("qty"), "order_type": o.get("order_type"),
                "order_class": o.get("order_class"), "stop_price": o.get("stop_price"),
                "take_profit_price": o.get("limit_price") if intent == "take_profit" else None,
                "submitted_at": o.get("submitted_at"), "mode": self.book,
                "parent_alpaca_id": parent_id,
                "reason": "Bracket exit leg" if parent_id else "Order placed outside NewsTrader",
                "raw": json.dumps(o)[:20000], **fields})
            changed = True
            if o.get("status") == "filled" and parent_id:
                await self._on_filled(o, intent)
        elif any(row.get(k) != v for k, v in fields.items() if k != "updated_at"):
            was_filled = row.get("status") == "filled"
            db.update("orders", row["id"], fields)
            changed = True
            if o.get("status") == "filled" and not was_filled:
                await self._on_filled(o, row.get("intent") or "external")
        for leg in o.get("legs") or []:
            changed |= await self._upsert_order(leg, parent_id=o["id"])
        return changed

    async def _on_filled(self, o: dict, intent: str) -> None:
        price = o.get("filled_avg_price")
        qty = o.get("filled_qty")
        label = {"open_long": "Bought", "open_short": "Shorted", "close_long": "Sold", "close_short": "Covered",
                 "take_profit": "Take-profit hit", "stop_loss": "Stop-loss hit"}.get(intent, "Filled")
        msg = f"{label}: {qty:g} {o['symbol']} @ ${price:,.2f}" if price and qty else f"{label}: {o['symbol']}"
        if intent in ("take_profit", "stop_loss", "close_long", "close_short"):
            pnl = self.realized_pnl_map().get(o["id"])
            if pnl is not None:
                msg += f" (P/L {'+' if pnl >= 0 else '-'}${abs(pnl):,.2f})"
        log.info(msg)
        await self._alert("trade_filled", msg, "", "trade")
        if crypto.is_crypto(o["symbol"]):
            self._kick_exits()  # a buy gets its safety stop now; a sale or a filled stop ends its plan

    def _kick_exits(self) -> None:
        exits = self.ctx.service("crypto_exits")
        if exits is not None and hasattr(exits, "kick"):
            exits.kick()

    async def track_order(self, order: dict) -> None:
        """Save what Alpaca says about an order (used by the crypto exit manager for buys it waits on)."""
        if await self._upsert_order(order):
            self.ctx.bus.publish("orders_changed", {})

    def record_exit_order(self, order: dict, signal_id, intent: str, reason: str, parent_id: str | None = None,
                          stop=None, tp=None) -> int:
        """Save a crypto safety stop or exit sale the exit manager placed (shown as a stop-loss / take-profit)."""
        db_id = self._save_order_row({
            "signal_id": signal_id, "alpaca_order_id": order["id"], "client_order_id": order.get("client_order_id"),
            "symbol": order["symbol"], "side": order.get("side"), "intent": intent, "qty": order.get("qty"),
            "order_type": order.get("order_type"), "order_class": order.get("order_class"),
            "status": order.get("status"), "stop_price": stop, "take_profit_price": tp,
            "filled_qty": order.get("filled_qty"), "filled_avg_price": order.get("filled_avg_price"),
            "submitted_at": order.get("submitted_at") or iso(), "filled_at": order.get("filled_at"),
            "updated_at": iso(), "mode": self.book, "parent_alpaca_id": parent_id,
            "reason": reason[:500], "raw": json.dumps(order)[:20000]})
        self.ctx.bus.publish("orders_changed", {})
        return db_id

    def realized_pnl_map(self) -> dict:
        """Realized P/L of every closing fill, matched within its own account (Alpaca paper, live, the simulator)."""
        rows = self.ctx.db.query(
            "SELECT alpaca_order_id AS id, symbol, side, filled_qty, filled_avg_price, filled_at, mode FROM orders "
            "WHERE filled_qty > 0 AND filled_avg_price IS NOT NULL")
        books: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            books[r.pop("mode") or "paper"].append(r)
        out: dict = {}
        for fills in books.values():
            out.update(realized_pnl(fills))
        return out

    # ------------------------------------------------------------------ risk context
    def _last_entries(self) -> dict[str, datetime]:
        rows = self.ctx.db.query(
            "SELECT symbol, MAX(submitted_at) AS last FROM orders WHERE intent IN ('open_long','open_short') "
            "AND status NOT IN ('rejected') GROUP BY symbol")
        out = {}
        for r in rows:
            dt = parse_iso(r["last"])
            if dt:
                out[r["symbol"]] = dt
        return out

    async def _asset(self, symbol: str) -> dict | None:
        cached = self._asset_cache.get(symbol)
        if cached and time.monotonic() - cached[0] < 3600:
            return cached[1]
        info = await asyncio.to_thread(self.broker.asset, symbol)
        self._asset_cache[symbol] = (time.monotonic(), info)
        return info

    async def _risk_context(self, symbol: str) -> RiskContext:
        if self.account is None:
            raise RuntimeError(self.last_error or "Trading account unavailable")
        s = self.ctx.config.settings
        a = self.account
        # entry orders (always market orders) that haven't filled yet
        pending = {o["symbol"] for o in self.open_orders
                   if o.get("status") in OPEN_STATUSES and not (o.get("filled_qty") or 0)
                   and o.get("order_type") == "market"}
        asset = await self._asset(symbol)
        return RiskContext(
            trading=s.trading, risk=s.risk,
            account=AccountSnapshot(equity=a["equity"], last_equity=a["last_equity"], buying_power=a["buying_power"],
                                    cash=a["cash"] or 0, shorting_enabled=a["shorting_enabled"],
                                    trading_blocked=a["trading_blocked"], blocked_reason=a.get("blocked_reason") or "",
                                    crypto_buying_power=a.get("non_marginable_buying_power")),
            positions=[PositionInfo(p["symbol"], p["qty"] or 0, p["market_value"] or 0) for p in self.positions],
            market_open=bool(self.clock and self.clock.get("is_open")),
            now=datetime.now(UTC),
            kill_engaged=self.ctx.state.kill_engaged,
            halted_today=self.ctx.state.halted_today,
            pending_symbols=pending,
            last_entry_at=self._last_entries(),
            asset=None if asset is None else AssetInfo(asset["tradable"], asset["shortable"], asset["easy_to_borrow"],
                                                       asset.get("min_order_size"), asset.get("price_increment")),
        )

    def holding_long(self, symbol: str) -> bool:
        symbol = crypto.normalize(symbol)
        return any(p["symbol"] == symbol and (p.get("qty") or 0) > 0 for p in self.positions)

    # ------------------------------------------------------------------ signal handling
    async def handle_signal(self, signal: dict, manual: bool = False) -> dict:
        """signal needs: id (optional), ticker, direction, confidence. Returns the action taken, with the decision
        trail ("trail": every step on the way, for the "Why did it trade?" card - see trail.py)."""
        trail = Trail(self.ctx.config.settings, signal, manual, self.broker_kind, self.ctx.state.mode)
        res = await self._decide(signal, manual, trail)
        res["trail"] = trail.finish(res)
        return res

    async def _decide(self, signal: dict, manual: bool, trail: Trail) -> dict:
        symbol = crypto.normalize(signal["ticker"])
        if self.broker is None:
            return self._result("blocked", "Not connected to a trading account (Settings -> Trading, or add Alpaca keys).")
        if signal.get("engine") == "chart" and not manual:  # chart signals are only ever traded by hand
            return self._result("review", "Signals from the chart alone are never traded automatically - approve it "
                                          "to trade.")
        if self._held_for_update:
            return self._result("blocked", UPDATE_HOLD)
        # The chart check: its reading is waited for (at most CHECK_TIMEOUT) before taking the lock, so a slow chart
        # never holds up other trades or the kill switch. Not when trading is stopped anyway (blocked below).
        state = self.ctx.state
        charts = None if manual or state.kill_engaged or state.halted_today else self.ctx.service("chart")
        if not hasattr(charts, "assess"):
            charts = None
        reading = None
        if charts is not None and charts.wanted(signal, self.holding_long(symbol)):
            reading = await charts.wait_reading(symbol)
        async with self._lock:
            if self._held_for_update:
                return self._result("blocked", UPDATE_HOLD)
            if self.ctx.state.kill_engaged:  # straight out, so the kill switch never waits behind queued signals
                return self._result("blocked", KILLED)
            try:
                await self.refresh()
                holding = self.holding_long(symbol)
                confidence = int(signal["confidence"])
                chart = None if charts is None else self._chart_check(charts, signal, holding, reading)
                trail.chart(chart, self._chart_skipped(manual, charts))
                if chart is not None:
                    confidence = chart.confidence
                action, why = decide_action(signal["direction"], confidence, self.ctx.config.settings.trading, holding)
                trail.check("Thresholds", {"ignore": STOP, "review": REVIEW}.get(action, PASS), why)
                if chart is not None and chart.adjust:
                    why += f" The chart changed the confidence {chart.adjust:+d} ({signal['confidence']} -> {confidence})."
                if manual and action in ("review", "ignore") and signal["direction"] in ("bullish", "bearish"):
                    # You approved it by hand: act as if it cleared the buy threshold.
                    action = "buy" if signal["direction"] == "bullish" else ("sell" if holding else "short")
                    why = "Manually approved."
                    trail.check("Approved by you", PASS, "You approved it by hand, so it counts as clearing the buy "
                                                         "threshold (every risk check still applies).")
                if crypto.is_crypto(symbol):
                    before = action
                    action, why = self._crypto_action(action, why, signal, holding, manual)
                    if action != before:
                        trail.check("Crypto rules", {"blocked": STOP, "ignore": STOP, "review": REVIEW}.get(action, INFO),
                                    why)
                if action == "blocked":
                    return self._result("blocked", why)
                if action == "review":
                    return self._result("review", why + (f" {chart.reason}" if chart is not None and chart.reason
                                                         and chart.verdict != "unavailable" else ""))
                if action == "ignore":
                    return self._result("ignored", why)
                if action == "sell":  # closing a position you hold: the chart never holds this back
                    return await self._close_long(symbol, signal, manual, why, trail)
                if crypto.is_crypto(symbol):
                    return await self._open_crypto(symbol, signal, manual, why,
                                                   chart_review=chart.review if chart is not None else "", trail=trail)
                return await self._open(symbol, "buy" if action == "buy" else "short", signal, manual, why,
                                        chart_review=chart.review if chart is not None else "", trail=trail)
            except Exception as exc:
                log.exception("Trade for %s failed", symbol)
                await self._alert("error", f"Trade error ({symbol})", str(exc), "error")
                return self._result("error", f"Error: {exc}")

    def _crypto_action(self, action: str, why: str, signal: dict, holding: bool, manual: bool) -> tuple[str, str]:
        """Crypto's own rules on top of decide_action(): never a short, only when crypto is on and the account can
        trade it, never while LIVE trading is on (crypto is paper only), and with "trade crypto on news" off a news
        signal waits for your approval."""
        s = self.ctx.config.settings.crypto
        if signal["direction"] == "bearish" and not holding and action in ("short", "ignore", "review"):
            return "ignore", NO_CRYPTO_SHORT
        if action == "buy":
            if not s.enabled:
                return "blocked", "Crypto trading is off (Settings -> Crypto)."
            if not getattr(self.broker, "supports_crypto", False):
                return "blocked", ("The built-in simulator can't trade crypto - crypto needs an Alpaca paper account "
                                   "(Settings -> Trading).")
            if self.ctx.state.mode == "live":
                return "blocked", "Crypto is paper only: NewsTrader doesn't buy crypto while LIVE trading is on."
        if action in ("buy", "sell") and not manual and not s.trade_on_news:
            return "review", ("Crypto news signals wait for your approval (Settings -> Crypto -> Trade crypto on news "
                              "is off).")
        return action, why

    def _chart_skipped(self, manual: bool, charts) -> str:
        """Why the chart check didn't change anything (for the decision trail)."""
        if self.ctx.config.settings.chart.confirm == "off":
            return "The chart check is off (Settings -> Charts)."
        if manual:
            return "Skipped - you approved it by hand."
        if charts is None:
            return "Skipped - trading is stopped, or the chart service isn't running."
        return ("Not needed - the chart couldn't change what happens here (for example a sell of a stock you hold, "
                "which the chart never holds back).")

    @staticmethod
    def _chart_check(charts, signal: dict, holding: bool, reading):
        """The chart check on a news signal from the reading fetched before the lock (None when it is off, couldn't
        change anything, or failed). A signal whose chart wasn't fetched - holding changed meanwhile - counts as
        having no up-to-date chart."""
        try:
            return charts.assess(signal, holding, reading)
        except Exception as exc:
            log.warning("Chart check for %s failed (traded without it): %s", signal.get("ticker"), exc)
            return None

    async def _open(self, symbol: str, side: str, signal: dict, manual: bool, why: str, chart_review: str = "",
                    trail: Trail | None = None) -> dict:
        trail = trail or Trail(self.ctx.config.settings, signal, manual)
        rctx = await self._risk_context(symbol)
        price, price_age, age_known = await self._price(symbol)
        direction = "bullish" if side == "buy" else "bearish"
        news_age = None if manual else await self._news_age(signal)
        pre_move = None if manual else await self._pre_move(symbol, direction, signal, price)
        decision = check_entry(symbol, side, price, rctx, manual=manual)
        if decision.halt_for_day and not self.ctx.state.halted_today:
            self.ctx.state.halt_for_today(decision.reason)
            await self._alert("daily_loss_limit", "Daily loss limit hit - trading stopped", decision.reason, "error")
        if not decision.allowed:
            log.info("Blocked %s %s: %s", side, symbol, decision.reason)
            trail.check("Risk checks", STOP, decision.reason)
            return self._result("blocked", decision.reason)
        trail.check("Risk checks", PASS, decision.reason, passed=STOCK_CHECKS)
        # Fresh data only, then don't chase: approving it by hand skips both. Both fail closed (unknown -> review).
        stale = self._fresh_check(trail, manual, news_age, price_age, age_known)
        if stale:
            log.info("Sent %s %s to manual review: %s", side, symbol, stale)
            return self._result("review", stale)
        limit = self.ctx.config.settings.trading.max_chase_pct
        chase = "" if manual else chase_check(direction, pre_move, limit)
        trail.check("Don't chase", REVIEW if chase else PASS, chase or self._chase_note(manual, pre_move, limit))
        if chase:
            log.info("Sent %s %s to manual review: %s", side, symbol, chase)
            return self._result("review", chase)
        if chart_review and not manual:  # the chart says the move already happened (or, in strict mode, disagrees)
            log.info("Sent %s %s to manual review: %s", side, symbol, chart_review)
            trail.check("Chart check", REVIEW, chart_review)
            return self._result("review", chart_review)
        coid = f"nt-{signal.get('id') or 'm'}-{uuid.uuid4().hex[:10]}"
        try:
            order = await asyncio.to_thread(self.broker.submit_bracket, symbol, "buy" if side == "buy" else "sell",
                                            decision.qty, decision.take_profit_price, decision.stop_price, coid)
        except Exception as exc:
            msg = f"{'The simulator' if self.broker_kind == 'simulator' else 'Alpaca'} rejected the {side} order " \
                  f"for {symbol}: {exc}"
            log.error(msg)
            trail.check("Order", STOP, msg)
            await self._alert("error", f"Order rejected ({symbol})", str(exc), "error")
            return self._result("error", msg)
        trail.check("Order", PASS, f"Bracket order sent to {self._broker_label()}: {decision.reason}")
        intent = "open_long" if side == "buy" else "open_short"
        db_id = self._record_order(order, signal, intent, decision.reason + (" [manual]" if manual else ""),
                                   est_price=decision.price, stop=decision.stop_price, tp=decision.take_profit_price)
        verb = "Bought" if side == "buy" else "Shorted"
        title = f"{verb} {decision.qty} {symbol} (~${decision.notional:,.0f})"
        detail = (f"Confidence {signal.get('confidence')} · stop ${decision.stop_price:,.2f} · "
                  f"target ${decision.take_profit_price:,.2f}")
        if signal.get("reasoning"):
            detail += f"\n{signal['reasoning']}"
        log.info("%s - %s", title, detail.replace("\n", " | "))
        await self._alert("trade_placed", title, detail, "trade")
        await self.refresh(force=True)
        return self._result("bought" if side == "buy" else "shorted", decision.reason, traded=True,
                            order_db_id=db_id, alpaca_order_id=order["id"])

    async def _open_crypto(self, symbol: str, signal: dict, manual: bool, why: str, chart_review: str = "",
                           trail: Trail | None = None) -> dict:
        """Buy a dollar amount of a coin at market, then give it an exit plan: a safety stop held at Alpaca (placed
        once the buy fills) and a take-profit NewsTrader watches (crypto_exits.py)."""
        trail = trail or Trail(self.ctx.config.settings, signal, manual)
        rctx = await self._risk_context(symbol)
        price, price_age, age_known = await self._price(symbol)
        news_age = None if manual else await self._news_age(signal)
        pre_move = None if manual else await self._pre_move(symbol, "bullish", signal, price)
        decision = check_crypto_entry(symbol, price, rctx, self.ctx.config.settings.crypto, manual=manual)
        if decision.halt_for_day and not self.ctx.state.halted_today:
            self.ctx.state.halt_for_today(decision.reason)
            await self._alert("daily_loss_limit", "Daily loss limit hit - trading stopped", decision.reason, "error")
        if not decision.allowed:
            log.info("Blocked crypto buy %s: %s", symbol, decision.reason)
            trail.check("Risk checks", STOP, decision.reason)
            return self._result("blocked", decision.reason)
        trail.check("Risk checks", PASS, decision.reason, passed=CRYPTO_CHECKS)
        stale = self._fresh_check(trail, manual, news_age, price_age, age_known)
        if stale:
            log.info("Sent crypto buy %s to manual review: %s", symbol, stale)
            return self._result("review", stale)
        limit = self.ctx.config.settings.trading.max_chase_pct
        chase = "" if manual else chase_check("bullish", pre_move, limit)
        trail.check("Don't chase", REVIEW if chase else PASS, chase or self._chase_note(manual, pre_move, limit))
        if chase:
            log.info("Sent crypto buy %s to manual review: %s", symbol, chase)
            return self._result("review", chase)
        if chart_review and not manual:
            log.info("Sent crypto buy %s to manual review: %s", symbol, chart_review)
            trail.check("Chart check", REVIEW, chart_review)
            return self._result("review", chart_review)
        # Nothing of this coin is held or waiting (checked above), so an old exit plan for it is over: end it, so it
        # never manages the new position with the old prices.
        for stop_id in crypto_exits.replace_plans(self.ctx.db, symbol, self.broker.mode):
            with contextlib.suppress(Exception):  # already filled or cancelled
                await asyncio.to_thread(self.broker.cancel_order, stop_id)
        coid = f"nt-{signal.get('id') or 'm'}-{uuid.uuid4().hex[:10]}"
        try:
            order = await asyncio.to_thread(self.broker.submit_crypto_buy, symbol, decision.notional, coid)
        except Exception as exc:
            msg = f"Alpaca rejected the crypto buy for {symbol}: {exc}"
            log.error(msg)
            trail.check("Order", STOP, msg)
            await self._alert("error", f"Order rejected ({symbol})", str(exc), "error")
            return self._result("error", msg)
        trail.check("Order", PASS, f"Market buy sent to Alpaca: {decision.reason}")
        db_id = self._record_order(order, signal, "open_long", decision.reason + (" [manual]" if manual else ""),
                                   est_price=decision.price, stop=decision.stop_price, tp=decision.take_profit_price)
        crypto_exits.create_plan(self.ctx.db, symbol, self.broker.mode, signal.get("id"), order, decision.stop_price,
                                 decision.stop_limit_price, decision.take_profit_price, decision.price)
        self._kick_exits()
        title = f"Bought ${decision.notional:,.0f} of {symbol} (~{decision.qty:.6g})"
        detail = (f"Confidence {signal.get('confidence')} · safety stop ${decision.stop_price:,.2f} (held at Alpaca) · "
                  f"take-profit ${decision.take_profit_price:,.2f} (watched while NewsTrader is open)")
        if signal.get("reasoning"):
            detail += f"\n{signal['reasoning']}"
        log.info("%s - %s", title, detail.replace("\n", " | "))
        await self._alert("trade_placed", title, detail, "trade")
        await self.refresh(force=True)
        return self._result("bought", decision.reason, traded=True, order_db_id=db_id, alpaca_order_id=order["id"])

    async def _cancel_crypto_stops(self, symbol: str) -> None:
        """Before selling a coin: cancel its safety stop (it holds the coins). close_position cancels anything left."""
        for plan in crypto_exits.open_plans(self.ctx.db, getattr(self.broker, "mode", None), symbol):
            if plan["stop_order_id"]:
                with contextlib.suppress(Exception):  # already filled or cancelled
                    await asyncio.to_thread(self.broker.cancel_order, plan["stop_order_id"])

    def _news_time(self, signal: dict, dated_only: bool = False) -> datetime | None:
        """When the story behind a signal came out (when it arrived, for live-stream transcripts). `dated_only` (the
        fresh-data check): a written story that doesn't say when it was published has no known time - when it
        arrived says nothing about how old it is."""
        row = None
        if signal.get("analysis_id"):
            row = self.ctx.db.query_one(
                "SELECT a.item_kind, n.published_at, n.received_at FROM analyses a "
                "JOIN news_items n ON n.id = a.item_id WHERE a.id = ?", (signal["analysis_id"],))
        if row is not None:
            if row["item_kind"] != "transcript":
                if row["published_at"]:
                    return parse_iso(row["published_at"])
                if dated_only:
                    return None
            if row["received_at"]:
                return parse_iso(row["received_at"])
        return parse_iso(signal.get("created_at"))

    async def _news_age(self, signal: dict) -> float | None:
        """Seconds since the story behind a signal came out (None = unknown, which the fresh-data check treats as
        too old - a written story with no publish time is unknown). A time in the future (a feed's clock is off)
        counts as just now."""
        try:
            news_at = await asyncio.to_thread(self._news_time, signal, True)
        except Exception as exc:
            log.warning("Couldn't tell when the news for %s came out: %s", signal.get("ticker"), exc)
            return None
        if news_at is None:
            return None
        return max(0.0, (datetime.now(UTC) - news_at).total_seconds())

    async def _price(self, symbol: str) -> tuple[float | None, float | None, bool]:
        """(latest price, its age in seconds, whether the broker can tell the age at all). Fetched right before the
        order, so sizing, the bracket prices and the chase check use the newest price there is."""
        info = getattr(self.broker, "latest_price_info", None)
        if info is None:  # a broker that can't say when its price is from
            return await asyncio.to_thread(self.broker.latest_price, symbol), None, False
        price, at = await asyncio.to_thread(info, symbol)
        age = None if at is None else max(0.0, (datetime.now(UTC) - at).total_seconds())
        return price, age, True

    def _fresh_check(self, trail: Trail, manual: bool, news_age: float | None, price_age: float | None,
                     age_known: bool) -> str:
        """Fresh data only (Settings -> Trading): writes the check on the trail and returns why the signal goes to
        manual review instead of being traded ("" = fresh enough). Approving it by hand skips it."""
        t = self.ctx.config.settings.trading
        if manual:
            trail.check("Fresh data", PASS, "Skipped - you approved it by hand.")
            return ""
        stale = freshness_check(news_age, price_age, t.max_news_age_minutes, t.max_price_age_seconds, age_known)
        if stale:
            trail.check("Fresh data", REVIEW, stale)
            return stale
        if not t.max_news_age_minutes and not (t.max_price_age_seconds and age_known):
            trail.check("Fresh data", PASS, "Off (Settings -> Trading -> Fresh data only).")
            return ""
        parts = []
        if t.max_news_age_minutes and news_age is not None:
            parts.append(f"news {news_age / 60:.1f} min old (limit {t.max_news_age_minutes} min)")
        if t.max_price_age_seconds and age_known and price_age is not None:
            parts.append(f"price {price_age:.0f} s old (limit {t.max_price_age_seconds} s)")
        trail.check("Fresh data", PASS, "Fresh: " + ", ".join(parts) + ".")
        return ""

    async def _pre_move(self, symbol: str, direction: str, signal: dict, price: float | None) -> float | None:
        """How far (%) the price already moved in the signal's direction since the news came out (looking back at
        most an hour). Saved on the signal. None when a price is missing or the lookup failed - then the chase check
        sends the signal to manual review (it fails closed)."""
        if not price:
            return None
        now = datetime.now(UTC)
        try:
            news_at = await asyncio.to_thread(self._news_time, signal)
            if news_at is None:
                return None
            ref = min(max(news_at, now - CHASE_LOOKBACK), now)
            monitor = self.ctx.service("market")
            then = monitor.price_near(symbol, ref, now) if hasattr(monitor, "price_near") else None
            if then is None:
                # bars from a bit earlier too: quiet stocks may not trade every minute on the free IEX feed
                bars = await asyncio.to_thread(self.broker.bars, symbol, ref - timedelta(minutes=15), now)
                then = price_at(bars, ref)
        except Exception as exc:
            log.debug("Couldn't check how far %s already moved: %s", symbol, exc)
            return None
        move = directional_return(direction, then, price)
        if move is not None and signal.get("id"):
            self.ctx.db.update("signals", signal["id"], {"pre_move_pct": round(move, 2)})
        return move

    async def _close_long(self, symbol: str, signal: dict, manual: bool, why: str, trail: Trail | None = None) -> dict:
        trail = trail or Trail(self.ctx.config.settings, signal, manual)
        rctx = await self._risk_context(symbol)
        decision = check_exit(symbol, rctx, manual=manual)
        if not decision.allowed:
            trail.check("Risk checks", STOP, decision.reason)
            return self._result("blocked", decision.reason)
        trail.check("Risk checks", PASS, decision.reason, passed=EXIT_CHECKS)
        coin = crypto.is_crypto(symbol)
        try:
            if coin:
                await self._cancel_crypto_stops(symbol)
            order = await asyncio.to_thread(self.broker.close_position, symbol)
        except Exception as exc:
            if coin:
                self._kick_exits()  # its safety stop was cancelled: the exit manager puts it back now
            trail.check("Order", STOP, f"Couldn't sell {symbol}: {exc}")
            await self._alert("error", f"Couldn't sell {symbol}", str(exc), "error")
            return self._result("error", f"Couldn't sell {symbol}: {exc}")
        trail.check("Order", PASS, f"Sell order for all of {symbol} sent to {self._broker_label()}.")
        db_id = self._record_order(order, signal, "close_long", decision.reason)
        if coin:
            crypto_exits.mark_closing(self.ctx.db, symbol, self.broker.mode, order["id"], "Sold on a bearish signal")
        title = f"Sold all {symbol} on bearish signal"
        await self._alert("trade_placed", title, signal.get("reasoning") or "", "trade")
        await self.refresh(force=True)
        return self._result("sold", decision.reason, traded=True, order_db_id=db_id, alpaca_order_id=order["id"])

    @staticmethod
    def _chase_note(manual: bool, pre_move: float | None, limit: float) -> str:
        if manual:
            return "Skipped - you approved it by hand."
        if not limit:
            return "Off (Settings -> Trading -> Don't chase)."
        return f"The price had moved {pre_move:+.1f}% toward the signal since the news (limit {limit:g}%)."

    def _save_order_row(self, values: dict) -> int:
        """Insert, or update if the trade stream already inserted this Alpaca order id."""
        existing = self.ctx.db.query_one("SELECT id FROM orders WHERE alpaca_order_id = ?", (values["alpaca_order_id"],))
        if existing is None:
            return self.ctx.db.insert("orders", values)
        keep_status = {k: v for k, v in values.items() if k not in ("status", "filled_qty", "filled_avg_price", "filled_at")}
        self.ctx.db.update("orders", existing["id"], keep_status)
        return existing["id"]

    def _record_order(self, order: dict, signal: dict, intent: str, reason: str, est_price=None, stop=None,
                      tp=None) -> int:
        db_id = self._save_order_row({
            "signal_id": signal.get("id"), "alpaca_order_id": order["id"], "client_order_id": order.get("client_order_id"),
            "symbol": order["symbol"], "side": order.get("side"), "intent": intent, "qty": order.get("qty"),
            "order_type": order.get("order_type"), "order_class": order.get("order_class"),
            "status": order.get("status"), "entry_price_est": est_price, "stop_price": stop, "take_profit_price": tp,
            "filled_qty": order.get("filled_qty"), "filled_avg_price": order.get("filled_avg_price"),
            "submitted_at": order.get("submitted_at") or iso(), "filled_at": order.get("filled_at"),
            "updated_at": iso(), "mode": self.book, "reason": reason, "raw": json.dumps(order)[:20000],
        })
        for leg in order.get("legs") or []:
            intent_leg = "take_profit" if leg.get("order_type") == "limit" else "stop_loss"
            self._save_order_row({
                "signal_id": signal.get("id"), "alpaca_order_id": leg["id"],
                "client_order_id": leg.get("client_order_id"), "symbol": leg["symbol"], "side": leg.get("side"),
                "intent": intent_leg, "qty": leg.get("qty"), "order_type": leg.get("order_type"),
                "order_class": leg.get("order_class"), "status": leg.get("status"),
                "stop_price": leg.get("stop_price"),
                "take_profit_price": leg.get("limit_price") if intent_leg == "take_profit" else None,
                "submitted_at": leg.get("submitted_at") or iso(), "updated_at": iso(), "mode": self.book,
                "parent_alpaca_id": order["id"], "reason": "Bracket exit leg", "raw": json.dumps(leg)[:20000]})
        self.ctx.bus.publish("orders_changed", {})
        return db_id

    @staticmethod
    def _result(action: str, reason: str, traded: bool = False, order_db_id: int | None = None,
                alpaca_order_id: str | None = None) -> dict:
        return {"action": action, "reason": reason, "traded": traded, "order_db_id": order_db_id,
                "alpaca_order_id": alpaca_order_id}

    # ------------------------------------------------------------------ manual controls
    async def manual_close(self, symbol: str) -> dict:
        if self.broker is None:
            raise RuntimeError("Not connected to a trading account")
        async with self._lock:
            if self._held_for_update:
                raise RuntimeError(UPDATE_HOLD)
            symbol = crypto.normalize(symbol)
            try:
                if crypto.is_crypto(symbol):
                    await self._cancel_crypto_stops(symbol)
                order = await asyncio.to_thread(self.broker.close_position, symbol)
            except Exception:
                if crypto.is_crypto(symbol):
                    self._kick_exits()  # its safety stop was cancelled: the exit manager puts it back now
                raise
            pos_long = order.get("side") == "sell"
            self._record_order(order, {}, "close_long" if pos_long else "close_short", "Closed manually")
            if crypto.is_crypto(symbol):
                crypto_exits.mark_closing(self.ctx.db, symbol, self.broker.mode, order["id"], "Sold by you")
            log.info("Manually closed %s", symbol)
        await self.refresh(force=True)
        return order

    async def cancel_order(self, alpaca_order_id: str) -> None:
        if self.broker is None:
            raise RuntimeError("Not connected to a trading account")
        await asyncio.to_thread(self.broker.cancel_order, alpaca_order_id)
        await self.refresh(force=True)

    async def kill(self, close_positions: bool = False, reason: str = "Kill switch pressed") -> dict:
        """Stop all trading and cancel every open order (optionally flatten every position)."""
        self.ctx.state.engage_kill_switch(reason)
        log.warning("KILL SWITCH engaged (%s). close_positions=%s", reason, close_positions)
        result = {"cancelled": 0, "closed": 0, "errors": []}
        if self.broker is not None:
            async with self._lock:
                try:
                    result["cancelled"] = await asyncio.to_thread(self.broker.cancel_all_orders)
                except Exception as exc:
                    result["errors"].append(f"cancel orders: {exc}")
                if close_positions:
                    try:
                        result["closed"] = await asyncio.to_thread(self.broker.close_all_positions)
                    except Exception as exc:
                        result["errors"].append(f"close positions: {exc}")
            await self.refresh(force=True)
        msg = f"Cancelled {result['cancelled']} open orders"
        if close_positions:
            msg += f", closing {result['closed']} positions"
        elif self.broker is not None and crypto_exits.open_plans(self.ctx.db, getattr(self.broker, "mode", None)):
            msg += (". Crypto safety stops were cancelled too - NewsTrader puts them back when you re-arm trading "
                    "(the take-profits wait too)")
        if result["errors"]:
            msg += ". Problems: " + "; ".join(result["errors"])
        await self._alert("kill_switch", "KILL SWITCH engaged - all trading stopped", msg, "error")
        return result

    async def rearm(self) -> None:
        self.ctx.state.release_kill_switch()
        log.warning("Trading re-armed (kill switch released)")
        self._kick_exits()  # crypto safety stops go back in
        await self._alert("kill_switch", "Trading re-armed", "Kill switch released by you.", "info")

    # ------------------------------------------------------------------ the built-in simulator
    async def reset_simulator(self, starting_cash: float | None = None) -> dict:
        """Start the built-in simulator over with fresh fake money: no positions, orders or account history. Its old
        orders stay in the Trade Log under their own name ("simulated (reset ...)"), so their profit and loss is never
        mixed with the new account's. Works whether or not the simulator is in use right now."""
        cash = float(self.ctx.config.settings.trading.sim_starting_cash if starting_cash is None else starting_cash)
        async with self._lock:
            broker = self.broker if self.broker_kind == "simulator" else None
            spare = broker is None  # not in use: reset its saved account with a throwaway copy
            if spare:
                from .sim_broker import SimBroker

                broker = await asyncio.to_thread(SimBroker, self.ctx.db, None, cash)
            await asyncio.to_thread(broker.reset, cash)
            if spare:
                with contextlib.suppress(Exception):
                    broker.data.client.close()
            stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
            still_open = ", ".join("?" for _ in OPEN_STATUSES)  # the reset cancelled them with the old account
            self.ctx.db.execute(f"UPDATE orders SET status = 'canceled', updated_at = ? WHERE mode = ? AND status IN "
                                f"({still_open})", (iso(), SIM_BOOK, *sorted(OPEN_STATUSES)))
            n = self.ctx.db.execute("UPDATE orders SET mode = ? WHERE mode = ?", (f"{SIM_BOOK} (reset {stamp})", SIM_BOOK))
            self.ctx.db.execute("DELETE FROM equity_snapshots WHERE mode = ?", (SIM_BOOK,))
        log.warning("The built-in simulator was reset to $%s of fake money (%d old orders kept in the Trade Log)",
                    f"{cash:,.0f}", n)
        if self.broker_kind == "simulator":
            await self.refresh(force=True)
        self.ctx.bus.publish("orders_changed", {})
        return broker.describe()

    # ------------------------------------------------------------------ trade log
    def trade_log(self, limit: int = 500, symbol: str | None = None, mode: str | None = None) -> list[dict]:
        sql = ("SELECT o.*, s.confidence, s.direction, s.reasoning AS signal_reasoning, s.source_name, "
               "s.news_published_at, s.news_received_at, s.decided_at, s.created_at AS signal_created_at, "
               "s.review_status FROM orders o LEFT JOIN signals s ON s.id = o.signal_id WHERE 1=1")
        params: list = []
        if symbol:
            sql += " AND o.symbol = ?"
            params.append(symbol.upper())
        if mode:
            sql += " AND o.mode = ?"
            params.append(mode)
        sql += " ORDER BY COALESCE(o.submitted_at, o.updated_at) DESC LIMIT ?"
        params.append(limit)
        rows = self.ctx.db.query(sql, params)
        pnl = self.realized_pnl_map()
        for r in rows:
            r.pop("raw", None)
            r["realized_pl"] = pnl.get(r["alpaca_order_id"])
            sig = {k: r.pop(k) for k in ("news_published_at", "news_received_at", "decided_at", "review_status")}
            sig["created_at"] = r.pop("signal_created_at")
            # entries and sells made for a signal (not their stop-loss / take-profit legs)
            entry = r["signal_id"] and not r.get("parent_alpaca_id") and r["intent"] in SIGNAL_INTENTS
            r["speed"] = signal_speed(sig, r["submitted_at"]) if entry else None
        return rows

    def trade_totals(self, rows: list[dict]) -> dict:
        """Closed trades, realized P/L and win rate of Trade Log rows from the account in use only (self.book), so
        the simulator, a reset simulator, Alpaca paper and live money never add up together."""
        pls = [r["realized_pl"] for r in rows
               if r.get("realized_pl") is not None and (r.get("mode") or "paper") == self.book]
        wins = sum(1 for pl in pls if pl > 0)
        return {"book": self.book, "closed": len(pls), "pl": round(sum(pls), 2),
                "win_rate": round(100 * wins / len(pls), 1) if pls else None}

    def today_realized(self) -> float:
        day_start = datetime.now(UTC) - timedelta(hours=24)
        pnl = self.realized_pnl_map()
        rows = self.ctx.db.query("SELECT alpaca_order_id FROM orders WHERE filled_at >= ?", (iso(day_start),))
        return round(sum(pnl.get(r["alpaca_order_id"], 0) for r in rows), 2)

    # ------------------------------------------------------------------ alerts
    async def _alert(self, kind: str, title: str, message: str, level: str = "info") -> None:
        alerts = self.ctx.service("alerts")
        if alerts is not None:
            try:
                await alerts.send(kind, title, message, level)
                return
            except Exception:
                log.debug("alert failed", exc_info=True)
        self.ctx.bus.publish("toast", {"kind": "error" if level == "error" else level, "title": title,
                                       "message": message})

