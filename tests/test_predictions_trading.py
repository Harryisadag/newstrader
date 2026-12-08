"""Prediction markets, paper trading: the order rules, the ticket maths, the Alpaca paper order client (request
bodies, paper address only, nothing in live mode), the built-in paper desk (fills, fees, waiting orders, settlement),
and the stock broker ignoring prediction contracts. All offline."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest

from newstrader.predictions import orders as O
from newstrader.predictions.alpaca import PAPER_TRADING, AlpacaPredictionBroker, parse_position
from newstrader.predictions.models import Market
from newstrader.predictions.orders import OrderRejected, make_request
from newstrader.predictions.sim import SimPredictionBroker, day_end
from newstrader.trading.broker import Broker, is_event_contract

NOW = datetime(2026, 12, 8, 17, 0, tzinfo=UTC)  # noon in New York


def market(ticker="KXFED-26DEC-T4.00", yes_bid=0.60, yes_ask=0.62, **kw) -> Market:
    base = dict(ticker=ticker, event_ticker=ticker.rsplit("-", 1)[0], status="active", yes_bid=yes_bid,
                yes_ask=yes_ask, no_bid=round(1 - yes_ask, 2) if yes_ask else None,
                no_ask=round(1 - yes_bid, 2) if yes_bid else None, volume_24h=5000,
                close_time=NOW + timedelta(days=2), title="Will the Fed cut?")
    base.update(kw)
    return Market(**base)


# ---------------------------------------------------------------------------------------------- order rules
@pytest.mark.parametrize("kw,why", [
    ({"order_type": "market"}, "Only limit orders"),
    ({"qty": 2.5}, "Whole contracts only"),
    ({"qty": 0}, "at least 1 contract"),
    ({"qty": "lots"}, "whole number"),
    ({"notional": 25}, "not a dollar amount"),
    ({"limit_price": 1.0}, "between $0.01 and $0.99"),
    ({"limit_price": 0}, "between $0.01 and $0.99"),
    ({"limit_price": 0.655}, "whole cents"),
    ({"outcome": "maybe"}, "Pick Yes or No"),
    ({"outcome": ""}, "Pick Yes or No"),
    ({"side": "short"}, "either a buy or a sell"),
    ({"ticker": "not a ticker!"}, "isn't a market ticker"),
    ({"time_in_force": "opg"}, "Time in force"),
    ({"time_in_force": "gtd"}, "needs the date"),
])
def test_order_shape_rules(kw, why):
    args = dict(ticker="KXFED-26DEC-T4.00", side="buy", outcome="yes", qty=10, limit_price=0.65)
    args.update(kw)
    with pytest.raises(OrderRejected, match=why.replace("$", r"\$").replace("(", r"\(")):
        make_request(**args)


def test_a_good_order():
    r = make_request("kxfed-26dec-t4.00", "BUY", "Yes", "10", "0.65", "GTC")
    assert (r.ticker, r.side, r.outcome, r.qty, r.limit_price, r.time_in_force) == (
        "KXFED-26DEC-T4.00", "buy", "yes", 10, 0.65, "gtc")
    g = make_request("KXFED-26DEC-T4.00", "buy", "no", 1, 0.04, "gtd", expires_at=datetime(2026, 12, 9))
    assert g.expires_at.tzinfo is not None


def test_ticket_maths():
    t = O.ticket(10, 0.65)
    assert (t["cost"], t["fees"], t["total"], t["payout_if_right"], t["profit_if_right"], t["loss_if_wrong"]) == (
        6.5, 0.2, 6.7, 10.0, 3.3, 6.7)
    assert t["break_even_pct"] == 67.0  # it has to win more than 67% of the time to pay off
    s = O.sale(10, 0.80, cost_basis=6.7)
    assert (s["proceeds"], s["fees"], s["net"], s["pnl"]) == (8.0, 0.2, 7.8, 1.1)


def test_one_side_per_market_and_no_self_trades():
    buy_no = make_request("KXA-1", "buy", "no", 1, 0.4)
    buy_yes = make_request("KXA-1", "buy", "yes", 1, 0.6)
    sell_yes = make_request("KXA-1", "sell", "yes", 3, 0.6)
    held = {"KXA-1": {"outcome": "yes", "qty": 5}}
    assert "You hold Yes" in O.check_positions(buy_no, held, [])
    assert O.check_positions(buy_yes, held, []) == ""
    assert "open order for No" in O.check_positions(buy_yes, {}, [{"ticker": "KXA-1", "side": "buy", "outcome": "no"}])
    assert "nothing to sell" in O.check_positions(make_request("KXA-1", "sell", "no", 1, 0.4), held, [])
    assert "nothing to sell" in O.check_positions(sell_yes, {}, [])
    assert "open buy for this contract" in O.check_positions(
        sell_yes, held, [{"ticker": "KXA-1", "side": "buy", "outcome": "yes", "qty": 1}])
    pending = [{"ticker": "KXA-1", "side": "sell", "outcome": "yes", "qty": 4, "filled_qty": 0}]
    assert "at most 1" in O.check_positions(sell_yes, held, pending)
    assert O.check_positions(make_request("KXA-1", "sell", "yes", 1, 0.6), held, pending) == ""


# ---------------------------------------------------------------------------------------------- Alpaca (paper only)
class Recorder:
    def __init__(self, answers=None):
        self.requests: list[httpx.Request] = []
        self.answers = answers or {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        key = (request.method, request.url.path)
        status, body = self.answers.get(key, (200, {}))
        return httpx.Response(status, json=body)


def alpaca(rec: Recorder, live=lambda: False) -> AlpacaPredictionBroker:
    async def no_sleep(_s):
        return None

    return AlpacaPredictionBroker("PKPAPER", "paper-secret", live,
                                  client=httpx.AsyncClient(transport=httpx.MockTransport(rec)), sleep=no_sleep)


def test_alpaca_order_body_matches_the_docs():
    req = make_request("KXFED-26DEC-T4.00", "buy", "yes", 10, 0.65, "day")
    assert AlpacaPredictionBroker.order_body(req) == {
        "symbol": "KXFED-26DEC-T4.00", "qty": "10", "side": "buy", "type": "limit", "limit_price": "0.65",
        "time_in_force": "day", "event_outcome": "yes"}
    sell = make_request("KXFED-26DEC-T4.00", "sell", "no", 3, 0.03, "gtd",
                        expires_at=datetime(2026, 12, 9, 5, tzinfo=UTC), client_order_id="nt-pm-1")
    body = AlpacaPredictionBroker.order_body(sell)
    assert body["event_outcome"] == "no" and body["side"] == "sell" and body["type"] == "limit"
    assert body["expires_at"] == "2026-12-09T05:00:00Z" and body["client_order_id"] == "nt-pm-1"
    assert "notional" not in body and "order_class" not in body


def test_alpaca_orders_go_to_the_paper_address_with_paper_keys():
    order = {"id": "41617d6b-566e-401b-b00f-8623f712eb2f", "symbol": "KXFED-26DEC-T4.00", "qty": "10",
             "filled_qty": "10", "filled_avg_price": "0.62", "side": "buy", "type": "limit", "limit_price": "0.65",
             "time_in_force": "day", "status": "filled", "asset_class": "event_contract", "event_outcome": "yes"}
    rec = Recorder({("POST", "/v2/orders"): (200, order)})

    async def go():
        return await alpaca(rec).place(make_request("KXFED-26DEC-T4.00", "buy", "yes", 10, 0.65))

    out = asyncio.run(go())
    req = rec.requests[0]
    assert str(req.url) == f"{PAPER_TRADING}/v2/orders" and req.method == "POST"
    assert req.headers["APCA-API-KEY-ID"] == "PKPAPER" and req.headers["APCA-API-SECRET-KEY"] == "paper-secret"
    assert out["status"] == "filled" and out["outcome"] == "yes" and out["filled_avg_price"] == 0.62


def test_nothing_is_sent_in_live_mode():
    rec = Recorder()

    async def go():
        b = alpaca(rec, live=lambda: True)
        for call in (b.place(make_request("KXA-1", "buy", "yes", 1, 0.5)), b.cancel("abc-1"), b.positions(),
                     b.orders(), b.account(), b.activities()):
            with pytest.raises(OrderRejected, match="paper only"):
                await call

    asyncio.run(go())
    assert rec.requests == []


def test_a_changed_address_is_refused():
    rec = Recorder()

    async def go():
        b = alpaca(rec)
        b.http.base = "https://api.alpaca.markets"  # the live address: never allowed
        with pytest.raises(OrderRejected, match="paper trading address"):
            await b.place(make_request("KXA-1", "buy", "yes", 1, 0.5))

    asyncio.run(go())
    assert rec.requests == []


def test_alpaca_refusal_reason_and_lists():
    stock = {"symbol": "AAPL", "asset_class": "us_equity", "qty": "2"}
    contract = {"symbol": "KXFED-26DEC-T4.00", "asset_class": "event_contract", "event_outcome": "no", "qty": "5",
                "avg_entry_price": "0.03", "cost_basis": "0.15", "market_value": "0.10", "current_price": "0.02"}
    rec = Recorder({("POST", "/v2/orders"): (403, {"code": 40310000, "message": "insufficient buying power"}),
                    ("GET", "/v2/positions"): (200, [stock, contract]),
                    ("GET", "/v2/orders"): (200, [{**stock, "id": "s1"}, {**contract, "id": "c1", "side": "buy"}]),
                    ("GET", "/v2/account/activities"): (200, [
                        {"id": "a1", "activity_type": "FILL", "symbol": "KXFED-26DEC-T4.00"},
                        {"id": "a2", "activity_type": "NTA", "symbol": "KXFED-26DEC-T4.00", "net_amount": "5.00",
                         "qty": "5", "date": "2026-12-10"}])})

    async def go():
        b = alpaca(rec)
        with pytest.raises(OrderRejected, match="Alpaca refused the order: insufficient buying power"):
            await b.place(make_request("KXA-1", "buy", "yes", 1, 0.5))
        return await b.positions(), await b.orders(), await b.activities()

    positions, orders, acts = asyncio.run(go())
    assert positions == [{"ticker": "KXFED-26DEC-T4.00", "outcome": "no", "qty": 5.0, "avg_price": 0.03, "cost": 0.25,
                          "broker_value": 0.1, "broker_price": 0.02}]
    assert [o["id"] for o in orders] == ["c1"] and orders[0]["outcome"] == "no"
    assert [a["id"] for a in acts] == ["a2"] and acts[0]["net_amount"] == 5.0
    params = dict(rec.requests[2].url.params)
    assert params["status"] == "all" and rec.requests[2].url.host == "paper-api.alpaca.markets"


def test_alpaca_cancel_path_is_checked():
    rec = Recorder()

    async def go():
        b = alpaca(rec)
        await b.cancel("41617d6b-566e-401b-b00f-8623f712eb2f")
        with pytest.raises(OrderRejected):
            await b.cancel("../account")

    asyncio.run(go())
    assert [(r.method, r.url.path) for r in rec.requests] == [("DELETE", "/v2/orders/41617d6b-566e-401b-b00f-8623f712eb2f")]


def test_position_cost_includes_the_buy_fee():
    p = parse_position({"symbol": "KXA-1", "qty": "10", "avg_entry_price": "0.62", "event_outcome": "yes"})
    assert p["cost"] == 6.4  # 10 x 0.62 + 10 x 0.02


# ---------------------------------------------------------------------------------------------- the built-in desk
@pytest.fixture
def sim(ctx):
    clock = SimpleNamespace(now=NOW)
    desk = SimPredictionBroker(ctx.db, starting_cash=100.0, now=lambda: clock.now)
    desk.clock = clock
    return desk


def buy(sim, outcome="yes", qty=10, limit=0.65, m=None, tif="day", ticker="KXFED-26DEC-T4.00"):
    return sim.place_now(make_request(ticker, "buy", outcome, qty, limit, tif), m or market(ticker))


def test_a_buy_fills_at_the_ask_not_the_limit(sim):
    o = buy(sim, limit=0.65)  # ask 0.62
    assert o["status"] == "filled" and o["filled_avg_price"] == 0.62 and o["fees"] == 0.2
    assert sim.account_now()["cash"] == round(100 - 6.2 - 0.2, 2)
    pos = asyncio.run(sim.positions())[0]
    assert (pos["outcome"], pos["qty"], pos["avg_price"], pos["cost"]) == ("yes", 10, 0.62, 6.4)


def test_buying_no_uses_the_no_ask(sim):
    o = buy(sim, outcome="no", qty=5, limit=0.40)  # no ask = 1 - yes bid = 0.40
    assert o["status"] == "filled" and o["filled_avg_price"] == 0.40


def test_a_low_limit_waits_and_holds_cash_back(sim):
    o = buy(sim, limit=0.55)
    assert o["status"] == "new" and o["filled_qty"] == 0
    acct = sim.account_now()
    assert acct["cash"] == 100.0 and acct["reserved"] == 5.7 and acct["buying_power"] == 94.3
    # the ask drops to 0.54: it fills at 0.54 on the next check
    sim.process({"KXFED-26DEC-T4.00": market(yes_bid=0.52, yes_ask=0.54)})
    filled = asyncio.run(sim.orders())[0]
    assert filled["status"] == "filled" and filled["filled_avg_price"] == 0.54
    assert sim.account_now()["cash"] == round(100 - 5.4 - 0.2, 2) and sim.reserved() == 0


def test_ioc_and_fok_cancel_instead_of_waiting(sim):
    for tif in ("ioc", "fok"):
        o = buy(sim, limit=0.55, tif=tif)
        assert o["status"] == "canceled" and "best ask is $0.62" in o["reason"]
    assert sim.account_now()["cash"] == 100.0


def test_rejections_before_anything_happens(sim):
    with pytest.raises(OrderRejected, match="Nobody is selling Yes"):
        buy(sim, m=market(yes_ask=None))
    with pytest.raises(OrderRejected, match="Not enough paper cash"):
        buy(sim, qty=200, limit=0.62)
    with pytest.raises(OrderRejected, match="isn't open"):
        buy(sim, m=market(status="closed"))
    with pytest.raises(OrderRejected, match="fresh price"):
        sim.place_now(make_request("KXFED-26DEC-T4.00", "buy", "yes", 1, 0.6), None)
    buy(sim)
    with pytest.raises(OrderRejected, match="You hold Yes"):
        buy(sim, outcome="no", limit=0.4)
    with pytest.raises(OrderRejected, match="nothing to sell"):
        sim.place_now(make_request("KXFED-26DEC-T4.00", "sell", "no", 1, 0.3), market())
    with pytest.raises(OrderRejected, match="Nobody is buying Yes"):
        sim.place_now(make_request("KXFED-26DEC-T4.00", "sell", "yes", 1, 0.3), market(yes_bid=None))


def test_selling_counts_both_fees(sim):
    buy(sim, qty=10, limit=0.62)  # cost 6.20 + 0.20
    o = sim.place_now(make_request("KXFED-26DEC-T4.00", "sell", "yes", 10, 0.70), market(yes_bid=0.75, yes_ask=0.77))
    assert o["status"] == "filled" and o["filled_avg_price"] == 0.75  # the best bid, above the limit
    assert o["realized_pnl"] == pytest.approx(7.5 - 0.2 - 6.4)
    assert sim.account_now()["cash"] == pytest.approx(100 - 6.4 + 7.3)
    assert asyncio.run(sim.positions()) == []


def test_partial_sale_keeps_the_rest(sim):
    buy(sim, qty=10, limit=0.62)
    sim.place_now(make_request("KXFED-26DEC-T4.00", "sell", "yes", 4, 0.60), market())
    pos = asyncio.run(sim.positions())[0]
    assert pos["qty"] == 6 and pos["cost"] == pytest.approx(6.4 * 0.6, abs=0.01)


def test_day_orders_expire_at_midnight_new_york(sim):
    assert day_end(NOW) == datetime(2026, 12, 9, 5, 0, tzinfo=UTC)  # midnight ET (EST = UTC-5)
    buy(sim, limit=0.50)
    gtc = buy(sim, limit=0.50, tif="gtc", ticker="KXCPI-26DEC-T0.3")
    sim.clock.now = datetime(2026, 12, 9, 5, 0, 1, tzinfo=UTC)
    sim.process({})
    states = {o["ticker"]: o["status"] for o in asyncio.run(sim.orders())}
    assert states == {"KXFED-26DEC-T4.00": "expired", gtc["ticker"]: "new"}


def test_kill_switch_and_closed_markets_cancel_waiting_orders(sim):
    buy(sim, limit=0.50)
    sim.process({}, killed=True)
    assert asyncio.run(sim.orders())[0]["reason"] == "the kill switch is on"
    buy(sim, limit=0.50, ticker="KXCPI-26DEC-T0.3")
    sim.process({"KXCPI-26DEC-T0.3": market("KXCPI-26DEC-T0.3", status="closed")})
    assert asyncio.run(sim.orders())[0]["reason"] == "the market closed"
    assert sim.reserved() == 0


@pytest.mark.parametrize("result,value,yes_paid", [("yes", None, 10.0), ("no", None, 0.0), ("scalar", 0.37, 3.7)])
def test_settlement_pays_the_winning_side(sim, result, value, yes_paid):
    buy(sim, qty=10, limit=0.62)
    buy(sim, outcome="no", qty=10, limit=0.40, ticker="KXCPI-26DEC-T0.3")
    cash = sim.account_now()["cash"]
    rows = sim.settle(market(status="finalized", result=result, settlement_value=value))
    assert len(rows) == 1 and rows[0]["payout"] == yes_paid and rows[0]["pnl"] == round(yes_paid - 6.4, 2)
    assert sim.account_now()["cash"] == pytest.approx(cash + yes_paid)
    assert [p["ticker"] for p in asyncio.run(sim.positions())] == ["KXCPI-26DEC-T0.3"]
    no_rows = sim.settle(market("KXCPI-26DEC-T0.3", status="finalized", result=result, settlement_value=value))
    assert no_rows[0]["payout"] == round(10 - yes_paid, 2)
    assert sim.settle(market(status="finalized", result=result)) == []  # only once


def test_unsettled_market_pays_nothing_yet(sim):
    buy(sim)
    assert sim.settle(market(status="closed")) == []
    assert asyncio.run(sim.positions())


def test_reset_needs_the_word(sim):
    buy(sim)
    with pytest.raises(PermissionError):
        sim.reset("reset please")
    acct = sim.reset("RESET", starting_cash=500)
    assert acct["cash"] == 500 and asyncio.run(sim.positions()) == []


# ---------------------------------------------------------------------------------------------- the stock broker
STOCK_POSITION = {"asset_id": "b0b6dd9d-8b9b-48a9-ba46-b9d54906e415", "symbol": "AAPL", "exchange": "NASDAQ",
                  "asset_class": "us_equity", "asset_marginable": True, "qty": "2", "avg_entry_price": "230.5",
                  "side": "long", "market_value": "462", "cost_basis": "461", "unrealized_pl": "1",
                  "unrealized_plpc": "0.002", "unrealized_intraday_pl": "1", "unrealized_intraday_plpc": "0.002",
                  "current_price": "231", "lastday_price": "229", "change_today": "0.008", "qty_available": "2"}
STOCK_ORDER = {"id": "61e69015-8549-4bfd-b9c3-01e75843f47d", "client_order_id": "x1",
               "created_at": "2026-12-08T15:00:00Z", "updated_at": "2026-12-08T15:00:01Z",
               "submitted_at": "2026-12-08T15:00:00Z", "asset_id": "b0b6dd9d-8b9b-48a9-ba46-b9d54906e415",
               "symbol": "AAPL", "asset_class": "us_equity", "qty": "2", "filled_qty": "0", "order_class": "simple",
               "order_type": "market", "type": "market", "side": "buy", "time_in_force": "day", "status": "new",
               "extended_hours": False}
EVENT_ROW = {"symbol": "KXFED-26DEC-T4.00", "asset_class": "event_contract", "event_outcome": "yes", "qty": "10",
             "id": "41617d6b-566e-401b-b00f-8623f712eb2f", "side": "buy", "status": "new"}


class FakeTrading:
    def __init__(self):
        self.calls = []

    def get(self, path, params=None):
        self.calls.append(("GET", path, params))
        return [STOCK_POSITION, EVENT_ROW] if path == "/positions" else [STOCK_ORDER, EVENT_ROW]

    def delete(self, path, params=None):
        self.calls.append(("DELETE", path, params))
        return [{"symbol": "AAPL", "status": 200}, {"symbol": "KXFED-26DEC-T4.00", "status": 200}]


def test_the_stock_broker_leaves_prediction_contracts_alone():
    b = Broker.__new__(Broker)  # no keys, no network
    b.trading = FakeTrading()
    assert [p["symbol"] for p in b.positions()] == ["AAPL"]
    orders = b.orders("open", symbols=["AAPL", "MSFT"])
    assert [o["symbol"] for o in orders] == ["AAPL"]
    assert b.trading.calls[1][2]["symbols"] == "AAPL,MSFT" and b.trading.calls[1][2]["status"] == "open"
    assert b.close_all_positions() == 2  # the kill switch's "close everything" still closes them all
    assert is_event_contract(EVENT_ROW) and not is_event_contract(STOCK_ORDER) and not is_event_contract(None)
