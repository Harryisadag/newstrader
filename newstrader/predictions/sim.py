"""The built-in prediction paper desk: pretend dollars, real Kalshi quotes, no account needed.

It fills exactly like Alpaca's paper trading for event contracts:
- a buy fills at the lowest ask when your limit is at or above it; a sell at the highest bid when your limit is at or
  below it. The size shown at that price is ignored (the whole order fills).
- a buy is rejected when nobody is selling (no ask), a sell when nobody is buying (no bid)
- an order that can't fill yet waits ("day" orders until midnight New York time, "gtc" until cancelled, "gtd" until
  its date); "ioc" and "fok" are cancelled straight away instead
- $0.02 fee per contract on every buy and every sale; cash only - a buy needs the cash for the contracts and the fee
- when Kalshi settles a market, each contract on the winning side pays $1.00 (or Kalshi's value for a rare scalar
  result) and the position closes

Everything is saved in the database (pm_orders / pm_positions / pm_settlements, book "simulator").
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from ..db import Database, iso, parse_iso, utcnow
from .models import Market
from .orders import OPEN_ORDER_STATES, OrderRejected, OrderRequest, check_positions, fees, side_name

log = logging.getLogger(__name__)

BOOK = "simulator"
STATE_KEY = "sim_account"
NEW_YORK = ZoneInfo("America/New_York")
RESET_PHRASE = "RESET"


def day_end(submitted: datetime) -> datetime:
    """A "day" order expires at the end of the calendar day in New York time (weekends and holidays too)."""
    local = submitted.astimezone(NEW_YORK)
    return datetime.combine(local.date() + timedelta(days=1), time(0, 0), NEW_YORK)


class SimPredictionBroker:
    kind = "simulator"
    label = "Built-in prediction paper desk"

    def __init__(self, db: Database, starting_cash: float = 1000.0, now=utcnow):
        self.db = db
        self.starting_cash = float(starting_cash)
        self._now = now
        if self._state() is None:
            self._save_state(self._fresh())

    # ------------------------------------------------------------------ account
    def _fresh(self) -> dict:
        return {"cash": round(self.starting_cash, 2), "starting_cash": round(self.starting_cash, 2),
                "started_at": iso(self._now()), "id": uuid.uuid4().hex[:8].upper()}

    def _state(self) -> dict | None:
        row = self.db.query_one("SELECT value FROM pm_state WHERE key = ?", (STATE_KEY,))
        if row is None:
            return None
        try:
            return json.loads(row["value"])
        except ValueError:
            return None

    def _save_state(self, state: dict) -> None:
        self.db.execute("INSERT INTO pm_state (key, value, updated_at) VALUES (?, ?, ?) ON CONFLICT(key) DO UPDATE "
                        "SET value = excluded.value, updated_at = excluded.updated_at",
                        (STATE_KEY, json.dumps(state), iso(self._now())))

    def _cash(self, delta: float) -> float:
        st = self._state() or self._fresh()
        st["cash"] = round(float(st["cash"]) + delta, 2)
        self._save_state(st)
        return st["cash"]

    def reserved(self) -> float:
        return round(float(self.db.scalar("SELECT COALESCE(SUM(reserved), 0) FROM pm_orders WHERE book = ? AND "
                                          "status IN ('new', 'partially_filled')", (BOOK,)) or 0), 2)

    async def account(self) -> dict:
        return self.account_now()

    def account_now(self) -> dict:
        st = self._state() or self._fresh()
        reserved = self.reserved()
        return {"cash": st["cash"], "buying_power": round(st["cash"] - reserved, 2), "reserved": reserved,
                "starting_cash": st["starting_cash"], "started_at": st["started_at"], "account_number": f"SIM-{st['id']}"}

    def reset(self, phrase: str, starting_cash: float | None = None) -> dict:
        if str(phrase or "").strip() != RESET_PHRASE:
            raise PermissionError(f"Type {RESET_PHRASE} to confirm - the prediction paper desk was not reset.")
        now = iso(self._now())
        self.db.execute("UPDATE pm_orders SET status = 'canceled', reserved = 0, reason = 'paper desk reset', "
                        "updated_at = ? WHERE book = ? AND status IN ('new', 'partially_filled')", (now, BOOK))
        self.db.execute("UPDATE pm_positions SET status = 'reset', closed_at = ?, updated_at = ? WHERE book = ? AND "
                        "status = 'open'", (now, now, BOOK))
        if starting_cash is not None:
            self.starting_cash = float(starting_cash)
        self._save_state(self._fresh())
        return self.account_now()

    # ------------------------------------------------------------------ reading
    def _order(self, row: dict) -> dict:
        return {"id": row["broker_order_id"], "db_id": row["id"], "ticker": row["ticker"], "side": row["side"],
                "outcome": row["outcome"], "qty": row["qty"], "filled_qty": row["filled_qty"] or 0,
                "filled_avg_price": row["filled_avg_price"], "limit_price": row["limit_price"],
                "time_in_force": row["time_in_force"], "status": row["status"], "submitted_at": row["submitted_at"],
                "filled_at": row["filled_at"], "updated_at": row["updated_at"], "reason": row["reason"] or "",
                "fees": row["fees"] or 0, "realized_pnl": row["realized_pnl"]}

    async def open_orders(self) -> list[dict]:
        return self.open_orders_now()

    def open_orders_now(self) -> list[dict]:
        return [self._order(r) for r in self.db.query("SELECT * FROM pm_orders WHERE book = ? AND status IN "
                                                       "('new', 'partially_filled') ORDER BY id", (BOOK,))]

    async def orders(self, status: str = "all", after: str | None = None, limit: int = 500) -> list[dict]:
        rows = self.db.query("SELECT * FROM pm_orders WHERE book = ? ORDER BY id DESC LIMIT ?", (BOOK, limit))
        return [self._order(r) for r in rows]

    def _positions(self) -> list[dict]:
        return self.db.query("SELECT * FROM pm_positions WHERE book = ? AND status = 'open' ORDER BY id", (BOOK,))

    async def positions(self) -> list[dict]:
        return [{"ticker": p["ticker"], "outcome": p["outcome"], "qty": p["qty"], "avg_price": p["avg_price"],
                 "cost": round(p["cost"], 2), "opened_at": p["opened_at"], "position_id": p["id"]}
                for p in self._positions()]

    def _held(self) -> dict[str, dict]:
        return {p["ticker"]: {"outcome": p["outcome"], "qty": p["qty"]} for p in self._positions()}

    # ------------------------------------------------------------------ orders
    async def place(self, req: OrderRequest, market: Market | None = None) -> dict:
        return self.place_now(req, market)

    def place_now(self, req: OrderRequest, market: Market | None) -> dict:
        now = self._now()
        why = check_positions(req, self._held(), self.open_orders_now())
        if why:
            raise OrderRejected(why)
        if market is None or market.ticker != req.ticker:
            raise OrderRejected("NewsTrader couldn't get a fresh price for this market - try again in a moment.")
        if not market.is_open or (market.close_time is not None and market.close_time <= now):
            raise OrderRejected("This market isn't open for trading any more.")
        name = side_name(req.outcome)
        if req.is_buy:
            ask = market.ask(req.outcome)
            if ask is None:
                raise OrderRejected(f"Nobody is selling {name} right now, so a buy can't fill (a buy is rejected when "
                                    "there's no ask).")
            need = round(req.qty * req.limit_price + fees(req.qty), 2)
            free = self.account_now()["buying_power"]
            if need > free + 1e-9:
                raise OrderRejected(f"Not enough paper cash: this needs ${need:,.2f} with fees and you have "
                                    f"${free:,.2f} free. Prediction contracts are cash only (no margin).")
            fill = ask if req.limit_price >= ask - 1e-9 else None
        else:
            bid = market.bid(req.outcome)
            if bid is None:
                raise OrderRejected(f"Nobody is buying {name} right now, so a sell can't fill (a sell is rejected when "
                                    "there's no bid).")
            fill = bid if req.limit_price <= bid + 1e-9 else None
        oid = f"sim-{uuid.uuid4().hex[:16]}"
        row = {"book": BOOK, "broker_order_id": oid, "client_order_id": req.client_order_id, "ticker": req.ticker,
               "side": req.side, "outcome": req.outcome, "qty": req.qty, "limit_price": req.limit_price,
               "time_in_force": req.time_in_force, "expires_at": iso(req.expires_at) if req.expires_at else None,
               "status": "new", "filled_qty": 0, "fees": 0, "reserved": 0, "submitted_at": iso(now),
               "updated_at": iso(now), "reason": ""}
        db_id = self.db.insert("pm_orders", row)
        if fill is not None:
            self._fill(db_id, req.ticker, req.side, req.outcome, req.qty, fill, now)
        elif req.time_in_force in ("ioc", "fok"):
            best = market.ask(req.outcome) if req.is_buy else market.bid(req.outcome)
            word = "ask" if req.is_buy else "bid"
            self.db.update("pm_orders", db_id, {"status": "canceled", "updated_at": iso(now),
                                                "reason": f"Didn't fill straight away (the best {word} is ${best:.2f})"})
        elif req.is_buy:
            self.db.update("pm_orders", db_id, {"reserved": round(req.qty * req.limit_price + fees(req.qty), 2)})
        return self._order(self.db.query_one("SELECT * FROM pm_orders WHERE id = ?", (db_id,)))

    def _fill(self, db_id: int, ticker: str, side: str, outcome: str, qty: int, px: float, now: datetime) -> None:
        fee = fees(qty)
        pnl = None
        pos = self.db.query_one("SELECT * FROM pm_positions WHERE book = ? AND ticker = ? AND outcome = ? AND "
                                "status = 'open'", (BOOK, ticker, outcome))
        if side == "buy":
            self._cash(-(qty * px + fee))
            if pos is None:
                self.db.insert("pm_positions", {"book": BOOK, "ticker": ticker, "outcome": outcome, "qty": qty,
                                                "avg_price": px, "cost": round(qty * px + fee, 4),
                                                "opened_at": iso(now), "updated_at": iso(now), "status": "open",
                                                "realized_pnl": 0})
            else:
                new_qty = pos["qty"] + qty
                self.db.update("pm_positions", pos["id"], {
                    "qty": new_qty, "avg_price": round((pos["avg_price"] * pos["qty"] + px * qty) / new_qty, 4),
                    "cost": round(pos["cost"] + qty * px + fee, 4), "updated_at": iso(now)})
        else:
            if pos is None or pos["qty"] < qty - 1e-9:  # checked before - can't happen
                raise OrderRejected("Nothing to sell.")
            net = qty * px - fee
            part = pos["cost"] * qty / pos["qty"]
            pnl = round(net - part, 4)
            self._cash(net)
            left = pos["qty"] - qty
            values = {"qty": left, "cost": round(pos["cost"] - part, 4), "updated_at": iso(now),
                      "realized_pnl": round((pos["realized_pnl"] or 0) + pnl, 4)}
            if left <= 1e-9:
                values.update(status="closed", closed_at=iso(now), qty=0, cost=0)
            self.db.update("pm_positions", pos["id"], values)
        self.db.update("pm_orders", db_id, {"status": "filled", "filled_qty": qty, "filled_avg_price": px,
                                            "fees": fee, "reserved": 0, "filled_at": iso(now), "updated_at": iso(now),
                                            "realized_pnl": pnl})

    async def cancel(self, order_id: str) -> None:
        self.cancel_now(order_id)

    def cancel_now(self, order_id: str, reason: str = "cancelled by you") -> None:
        row = self.db.query_one("SELECT * FROM pm_orders WHERE book = ? AND broker_order_id = ?", (BOOK, order_id))
        if row is None:
            raise OrderRejected("No such order.")
        if row["status"] not in OPEN_ORDER_STATES:
            raise OrderRejected(f"That order is already {row['status']}.")
        self.db.update("pm_orders", row["id"], {"status": "canceled", "reserved": 0, "reason": reason,
                                                "updated_at": iso(self._now())})

    def process(self, quotes: dict[str, Market], killed: bool = False) -> list[dict]:
        """Fill, expire or cancel the waiting orders against fresh quotes. Returns the orders that changed."""
        now = self._now()
        changed = []
        for o in self.db.query("SELECT * FROM pm_orders WHERE book = ? AND status IN ('new', 'partially_filled') "
                               "ORDER BY id", (BOOK,)):
            expires = parse_iso(o["expires_at"]) if o["time_in_force"] == "gtd" else (
                day_end(parse_iso(o["submitted_at"])) if o["time_in_force"] == "day" else None)
            m = quotes.get(o["ticker"])
            reason, status = "", ""
            if killed and o["side"] == "buy":
                status, reason = "canceled", "the kill switch is on"
            elif expires is not None and now >= expires:
                status, reason = "expired", "it expired"
            elif m is not None and (not m.is_open or (m.close_time is not None and m.close_time <= now)):
                status, reason = "canceled", "the market closed"
            if status:
                self.db.update("pm_orders", o["id"], {"status": status, "reserved": 0, "reason": reason,
                                                      "updated_at": iso(now)})
                changed.append(o)
                continue
            if m is None:
                continue
            if o["side"] == "buy":
                ask = m.ask(o["outcome"])
                if ask is not None and o["limit_price"] >= ask - 1e-9:
                    self._fill(o["id"], o["ticker"], "buy", o["outcome"], int(o["qty"]), ask, now)
                    changed.append(o)
            else:
                bid = m.bid(o["outcome"])
                pos = self._held().get(o["ticker"])
                if bid is not None and o["limit_price"] <= bid + 1e-9 and pos and pos["qty"] >= o["qty"] - 1e-9:
                    self._fill(o["id"], o["ticker"], "sell", o["outcome"], int(o["qty"]), bid, now)
                    changed.append(o)
        return changed

    def settle(self, market: Market) -> list[dict]:
        """Kalshi resolved `market`: pay out every open position on it. Returns the settlement rows."""
        if market.result == "void" and market.is_settled:
            values = None  # refunded at what was paid
        else:
            values = {o: market.payout(o) for o in ("yes", "no")}
            if values["yes"] is None:
                return []
        now = self._now()
        out = []
        for o in self.db.query("SELECT * FROM pm_orders WHERE book = ? AND ticker = ? AND status IN "
                               "('new', 'partially_filled')", (BOOK, market.ticker)):
            self.db.update("pm_orders", o["id"], {"status": "canceled", "reserved": 0, "reason": "the market resolved",
                                                  "updated_at": iso(now)})
        for p in self.db.query("SELECT * FROM pm_positions WHERE book = ? AND ticker = ? AND status = 'open'",
                               (BOOK, market.ticker)):
            each = p["avg_price"] if values is None else values[p["outcome"]]
            payout = round(p["qty"] * each, 2)
            pnl = round(payout - p["cost"], 2)
            self._cash(payout)
            self.db.update("pm_positions", p["id"], {"status": "settled", "closed_at": iso(now), "updated_at": iso(now),
                                                     "realized_pnl": round((p["realized_pnl"] or 0) + pnl, 4)})
            row = {"book": BOOK, "ticker": market.ticker, "outcome": p["outcome"], "qty": p["qty"],
                   "payout_per_contract": each, "payout": payout, "cost": round(p["cost"], 2), "pnl": pnl,
                   "result": market.result, "settled_at": iso(now), "source": "kalshi", "ref": f"pos-{p['id']}",
                   "note": "refunded (the market was voided)" if values is None else ""}
            self.db.insert("pm_settlements", row)
            out.append(row)
        return out

