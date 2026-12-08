"""Risk checks for prediction orders (pure functions).

Two kinds of check:
- HARD limits are never skipped: paper only, the kill switch, the daily loss limit, the exchange's rules (open
  market, someone on the other side, one side per market, whole contracts, cash), no new buys in the last minutes
  before a market closes, and the money limits (per trade, total exposure, number of open positions).
- REVIEW checks are judgement calls: the price band (longshots and near-sure things), liquidity (24-hour volume and
  spread) and the per-market cooldown. Approving an order by hand skips only these - never a hard limit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .models import Market
from .orders import OrderRequest, check_positions, fees, side_name

HARD, REVIEW = "hard", "review"


@dataclass
class Check:
    name: str
    passed: bool
    kind: str
    reason: str = ""

    def as_dict(self) -> dict:
        return {"name": self.name, "passed": self.passed, "kind": self.kind, "reason": self.reason}


@dataclass
class RiskState:
    """What the checks need to know about the account right now."""

    enabled: bool = True
    live: bool = False
    killed: bool = False
    halted: bool = False
    halted_reason: str = ""
    cash: float = 0.0  # free to spend (paper cash minus what waiting buy orders hold back)
    exposure: float = 0.0  # dollars in open positions (what they cost) plus waiting buy orders
    open_markets: int = 0  # markets with an open position
    held: dict[str, dict] = field(default_factory=dict)  # {ticker: {"outcome", "qty"}}
    open_orders: list[dict] = field(default_factory=list)
    last_trade_at: dict[str, datetime] = field(default_factory=dict)  # {ticker: last order}


@dataclass
class Verdict:
    checks: list[Check]
    manual: bool

    @property
    def hard_failures(self) -> list[Check]:
        return [c for c in self.checks if not c.passed and c.kind == HARD]

    @property
    def review_failures(self) -> list[Check]:
        return [c for c in self.checks if not c.passed and c.kind == REVIEW]

    @property
    def allowed(self) -> bool:
        return not self.hard_failures and (self.manual or not self.review_failures)

    @property
    def reason(self) -> str:
        bad = self.hard_failures or ([] if self.manual else self.review_failures)
        return " ".join(c.reason for c in bad)

    def as_dict(self) -> dict:
        return {"allowed": self.allowed, "manual": self.manual, "reason": self.reason,
                "checks": [c.as_dict() for c in self.checks]}


def check_order(req: OrderRequest, m: Market | None, s, st: RiskState, now: datetime, manual: bool) -> Verdict:
    """Every check for one order. `s` = the predictions settings; `manual` = approved / placed by hand."""
    checks: list[Check] = []

    def add(name: str, ok: bool, kind: str, reason: str) -> None:
        checks.append(Check(name, bool(ok), kind, "" if ok else reason))

    add("Paper only", not st.live, HARD, "Prediction markets are paper only, and NewsTrader is in LIVE (real-money) "
        "mode - restart NewsTrader to go back to paper.")
    add("Turned on", st.enabled, HARD, "Prediction markets are off (Settings -> Prediction markets).")
    if req.is_buy:
        add("Kill switch", not st.killed, HARD, "The kill switch is on - re-arm trading to buy again.")
        add("Daily loss limit", not st.halted, HARD, st.halted_reason or "The daily loss limit was hit - no new buys "
                                                                          "until the next trading day.")
    if m is None:
        add("Market", False, HARD, "NewsTrader couldn't get this market's price - try again in a moment.")
        return Verdict(checks, manual)
    open_now = m.is_open and (m.close_time is None or m.close_time > now)
    add("Market open", open_now, HARD, "This market isn't open for trading.")
    rule = check_positions(req, st.held, st.open_orders)
    add("One side per market", not rule, HARD, rule)
    name = side_name(req.outcome)
    if not req.is_buy:
        add("Someone is buying", m.bid(req.outcome) is not None, HARD,
            f"Nobody is buying {name} right now, so it can't be sold yet.")
        return Verdict(checks, manual)

    ask = m.ask(req.outcome)
    add("Someone is selling", ask is not None, HARD, f"Nobody is selling {name} right now, so a buy can't fill.")
    minutes = float(s.no_trade_minutes_before_close)
    closing = m.close_time is not None and m.close_time - now <= timedelta(minutes=minutes)
    add("Not about to close", not closing, HARD,
        f"This market closes in under {minutes:g} minutes - no new buys that late (prices can jump on the result).")
    cost = round(req.qty * req.limit_price + fees(req.qty), 2)
    add("Per-trade limit", cost <= s.max_per_trade_usd + 1e-9, HARD,
        f"This order costs ${cost:,.2f} with fees - more than your ${s.max_per_trade_usd:,.2f} per-trade limit.")
    add("Total exposure", st.exposure + cost <= s.max_total_exposure_usd + 1e-9, HARD,
        f"It would put ${st.exposure + cost:,.2f} into prediction markets - more than your "
        f"${s.max_total_exposure_usd:,.2f} total limit.")
    new_market = req.ticker not in st.held
    add("Open positions", not new_market or st.open_markets < s.max_open_positions, HARD,
        f"You already hold {st.open_markets} prediction positions (limit {s.max_open_positions}).")
    add("Cash", cost <= st.cash + 1e-9, HARD,
        f"Not enough paper cash: this needs ${cost:,.2f} with fees and ${max(0.0, st.cash):,.2f} is free.")

    px = ask if ask is not None else req.limit_price
    lo, hi = float(s.min_price), float(s.max_price)
    add("Price band", lo - 1e-9 <= px <= hi + 1e-9, REVIEW,
        f"{name} costs ${px:.2f}. Below ${lo:.2f} (a longshot) or above ${hi:.2f} (a near-sure thing) the "
        "risk/reward is bad after the $0.02 fees.")
    spread = m.spread
    liquid = m.volume_24h >= s.min_volume_24h and spread is not None and spread <= s.max_spread + 1e-9
    spread_text = f"${spread:.2f}" if spread is not None else "unknown"
    add("Liquidity", liquid, REVIEW,
        f"Thin market: {m.volume_24h:,.0f} contracts traded in 24 h (want {s.min_volume_24h:,.0f}+) and a spread "
        f"of {spread_text} (want ${s.max_spread:.2f} or less).")
    last = st.last_trade_at.get(req.ticker)
    cool = timedelta(minutes=float(s.cooldown_minutes))
    add("Cooldown", last is None or now - last >= cool, REVIEW,
        f"An order on this market went in less than {s.cooldown_minutes} minutes ago.")
    return Verdict(checks, manual)
