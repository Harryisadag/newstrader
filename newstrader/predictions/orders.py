"""Event-contract order rules, fees and the ticket maths (pure functions).

The rules are Alpaca's (and Kalshi's), checked before anything is sent so every rejection comes with a plain reason:
limit orders only, $0.01-$0.99 in whole cents, whole contracts, `event_outcome` yes or no, cash only, every position
long, and never Yes and No on the same market at once (held or ordered).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime

from .models import OUTCOMES, TICKER_RE

FEE = 0.02  # dollars per contract, per side (buy and sell): $0.01 Kalshi + $0.01 Alpaca
MIN_PRICE, MAX_PRICE = 0.01, 0.99
TIME_IN_FORCE = ("day", "gtc", "ioc", "fok", "gtd")
OPEN_ORDER_STATES = {"new", "accepted", "pending_new", "partially_filled", "held", "accepted_for_bidding",
                     "pending_replace", "replaced", "calculated", "open"}


class OrderRejected(Exception):
    """An order that breaks a rule. The message says why in plain words."""


@dataclass
class OrderRequest:
    ticker: str
    side: str  # buy | sell
    outcome: str  # yes | no
    qty: int
    limit_price: float
    time_in_force: str = "day"
    expires_at: datetime | None = None  # gtd only
    client_order_id: str = ""

    @property
    def is_buy(self) -> bool:
        return self.side == "buy"


def other(outcome: str) -> str:
    return "no" if outcome == "yes" else "yes"


def side_name(outcome: str) -> str:
    return "Yes" if outcome == "yes" else "No"


def make_request(ticker, side, outcome, qty, limit_price, time_in_force="day", expires_at=None,
                 client_order_id="", order_type="limit", notional=None) -> OrderRequest:
    """Check the shape of an order and build it. Raises OrderRejected with the reason."""
    t = str(ticker or "").strip().upper()
    if not TICKER_RE.match(t):
        raise OrderRejected("That isn't a market ticker.")
    side = str(side or "").strip().lower()
    if side not in ("buy", "sell"):
        raise OrderRejected("An order is either a buy or a sell.")
    outcome = str(outcome or "").strip().lower()
    if outcome not in OUTCOMES:
        raise OrderRejected("Pick Yes or No (every prediction order needs one).")
    if str(order_type or "limit").lower() != "limit":
        raise OrderRejected("Only limit orders are allowed for prediction markets (you set the most you'll pay or "
                            "the least you'll take). Market, stop and trailing orders are rejected.")
    if notional not in (None, "", 0):
        raise OrderRejected("Prediction orders are for a number of contracts, not a dollar amount.")
    try:
        q = float(qty)
    except (TypeError, ValueError):
        raise OrderRejected("The number of contracts must be a whole number, like 5.") from None
    if not math.isfinite(q) or q != int(q):
        raise OrderRejected(f"Whole contracts only - {qty} isn't a whole number.")
    if q < 1:
        raise OrderRejected("Buy or sell at least 1 contract.")
    try:
        p = float(limit_price)
    except (TypeError, ValueError):
        raise OrderRejected("Set a limit price between $0.01 and $0.99.") from None
    if not math.isfinite(p) or p < MIN_PRICE - 1e-9 or p > MAX_PRICE + 1e-9:
        raise OrderRejected("The limit price must be between $0.01 and $0.99 (a contract pays $1.00 if it wins).")
    if abs(p * 100 - round(p * 100)) > 1e-6:
        raise OrderRejected("Prices go in whole cents, like $0.65.")
    tif = str(time_in_force or "day").strip().lower()
    if tif not in TIME_IN_FORCE:
        raise OrderRejected("Time in force must be day, gtc, ioc, fok or gtd.")
    if tif == "gtd":
        if not isinstance(expires_at, datetime):
            raise OrderRejected("'Good till date' needs the date and time it should expire.")
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
    else:
        expires_at = None
    return OrderRequest(ticker=t, side=side, outcome=outcome, qty=int(q), limit_price=round(p, 2),
                        time_in_force=tif, expires_at=expires_at, client_order_id=str(client_order_id or "")[:48])


def fees(qty: int) -> float:
    return round(FEE * int(qty), 2)


def ticket(qty: int, price: float, outcome: str = "yes") -> dict:
    """What a buy of `qty` contracts at `price` costs and can win, after the $0.02 fee per contract."""
    qty, price = int(qty), float(price)
    cost = round(qty * price, 2)
    fee = fees(qty)
    total = round(cost + fee, 2)
    payout = float(qty)
    return {"qty": qty, "price": round(price, 2), "outcome": outcome, "cost": cost, "fees": fee, "total": total,
            "payout_if_right": payout, "profit_if_right": round(payout - total, 2), "loss_if_wrong": total,
            # the chance it must have to break even when held to the end: (price + fee) per $1 payout
            "break_even_pct": round((price + FEE) * 100, 1)}


def sale(qty: int, price: float, cost_basis: float) -> dict:
    """What selling `qty` contracts at `price` brings in after fees, and the profit against what they cost."""
    proceeds = round(int(qty) * float(price), 2)
    fee = fees(qty)
    net = round(proceeds - fee, 2)
    return {"qty": int(qty), "price": round(float(price), 2), "proceeds": proceeds, "fees": fee, "net": net,
            "pnl": round(net - cost_basis, 2)}


def check_positions(req: OrderRequest, held: dict[str, dict], open_orders: list[dict]) -> str:
    """Alpaca's one-side-per-market and self-trade rules, before sending. `held`: {ticker: {"outcome", "qty"}};
    `open_orders`: dicts with ticker, side, outcome, qty, filled_qty. Returns the reason, or "" if fine."""
    pos = held.get(req.ticker)
    mine = [o for o in open_orders if o.get("ticker") == req.ticker]
    if req.is_buy:
        if pos and pos.get("qty") and pos.get("outcome") == other(req.outcome):
            return (f"You hold {side_name(pos['outcome'])} on this market. You can't hold Yes and No on the same "
                    f"market - sell your {side_name(pos['outcome'])} first.")
        if any(o.get("outcome") == other(req.outcome) for o in mine):
            return (f"You have an open order for {side_name(other(req.outcome))} on this market. Cancel it first - "
                    "you can't have orders for both Yes and No on one market.")
        return ""
    if not pos or not pos.get("qty") or pos.get("outcome") != req.outcome:
        return f"You don't hold any {side_name(req.outcome)} on this market, so there's nothing to sell."
    if any(o.get("side") == "buy" and o.get("outcome") == req.outcome for o in mine):
        return ("You have an open buy for this contract. Cancel it first - the sell would trade against your own "
                "order.")
    selling = sum(max(0.0, float(o.get("qty") or 0) - float(o.get("filled_qty") or 0))
                  for o in mine if o.get("side") == "sell" and o.get("outcome") == req.outcome)
    free = float(pos["qty"]) - selling
    if req.qty > free + 1e-9:
        extra = f" ({selling:g} are already in open sell orders)" if selling else ""
        return f"You can sell at most {max(0, int(free))} {side_name(req.outcome)} contracts{extra}."
    return ""
