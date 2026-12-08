"""Prediction markets, data layer: the parsers (on real Kalshi / Alpaca / Polymarket answers saved in
tests/fixtures/predictions), the rate-limited HTTP client, the three clients and the market index. All offline."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from newstrader.predictions import models as M
from newstrader.predictions.alpaca import AlpacaEventData
from newstrader.predictions.http import JsonSource
from newstrader.predictions.index import MarketIndex, in_categories, norm_category
from newstrader.predictions.kalshi import KALSHI, KalshiPublic
from newstrader.predictions.polymarket import PolymarketPublic
from newstrader.solana.limiter import Limiter

FIX = Path(__file__).parent / "fixtures" / "predictions"


def load(name: str):
    data = json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))
    if isinstance(data, dict) and "_note" in data:
        data = {k: v for k, v in data.items() if k != "_note"}
        if set(data) == {"data"}:
            return data["data"]
    return data


class FakeTime:
    def __init__(self):
        self.t = 1000.0
        self.slept: list[float] = []

    def clock(self) -> float:
        return self.t

    def wall(self) -> float:
        return 1_800_000_000.0 + self.t

    async def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


def mock_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# ---------------------------------------------------------------------------------------------- Kalshi parsers
def test_series_and_series_list():
    s = M.parse_series_answer(load("kalshi_series_fed"))
    assert (s.ticker, s.title, s.category, s.tags, s.frequency) == ("KXFED", "Fed funds rate", "Economics", ["Fed"],
                                                                    "custom")
    rows = M.parse_series_list(load("kalshi_series_list"))
    assert len(rows) == 6 and all(r.category == "Economics" for r in rows)
    by = {r.ticker: r for r in rows}
    assert by["KXSIENNAMSRP"].tags == ["Inflation", "Company news"]
    assert by["KXAKSALMON"].tags == []  # "tags": null


def test_one_market_prices_and_fields():
    m = M.parse_market_answer(load("kalshi_market_fed"))
    assert m.ticker == "KXFED-26DEC-T4.00" and m.event_ticker == "KXFED-26DEC" and m.series_ticker == "KXFED"
    assert (m.yes_bid, m.yes_ask, m.no_bid, m.no_ask) == (0.98, 0.99, 0.01, 0.02)
    assert m.implied_probability == 0.985 and m.spread == 0.01
    assert m.last_price == 0.98 and m.volume_24h == pytest.approx(17016.45) and m.open_interest > 300000
    assert m.close_time == datetime(2026, 12, 9, 18, 55, tzinfo=UTC)
    assert m.expected_expiration_time == datetime(2026, 12, 9, 19, 5, tzinfo=UTC)
    assert m.status == "active" and m.is_open and not m.is_settled and m.result == ""
    assert m.strike_type == "greater" and m.floor_strike == 4.0 and m.can_close_early
    assert "greater than 4.00%" in m.rules_primary and "2:05 PM ET" in m.rules_secondary
    assert m.question().startswith("Will the upper bound of the federal funds rate be above 4.00%")
    assert m.ask("yes") == 0.99 and m.ask("no") == 0.02 and m.bid("no") == 0.01
    assert m.payout("yes") is None  # not settled yet
    d = m.as_dict()
    assert d["close_time"] == "2026-12-09T18:55:00Z" and d["implied_probability"] == 0.985 and d["is_open"]


def test_no_bid_and_no_ask_become_none():
    ev, cursor = M.parse_events(load("kalshi_events_fed"))
    assert cursor and len(ev) == 1
    e = ev[0]
    assert e.event_ticker == "KXFED-26DEC" and e.category == "Economics" and e.series_ticker == "KXFED"
    m = e.markets[0]
    assert m.ticker == "KXFED-26DEC-T2.75" and m.category == "Economics" and m.event_title == e.title
    # Kalshi says yes ask 1.00 (nobody selling Yes) and no bid 0 (nobody buying No)
    assert m.yes_ask is None and m.no_bid is None and m.yes_bid == 0.99 and m.no_ask == 0.01
    assert m.spread is None and m.implied_probability == 0.99  # the last trade


def test_events_without_markets():
    ev, cursor = M.parse_events(load("kalshi_events_cpi"))
    assert [e.event_ticker for e in ev] == ["KXCPI-26NOV", "KXCPI-26DEC", "KXCPI-27JAN"]
    assert ev[1].title == "CPI in December" and ev[1].sub_title == "In Dec 2026" and ev[1].markets == []
    assert cursor == "CgYIqPy32wYSC0tYQ1BJLTI3SkFO"


def test_combo_markets_are_flagged():
    rows, cursor = M.parse_markets(load("kalshi_markets_open"))
    assert rows and all(m.combo for m in rows) and cursor


def test_settled_market():
    rows, _ = M.parse_markets(load("kalshi_market_settled"))
    m = rows[0]
    assert m.status == "finalized" and m.result == "no" and m.settlement_value == 0.0 and m.is_settled
    assert m.payout("yes") == 0.0 and m.payout("no") == 1.0
    yes = M.Market(ticker="X-1", status="finalized", result="yes")
    assert yes.payout("yes") == 1.0 and yes.payout("no") == 0.0
    scalar = M.Market(ticker="X-2", status="finalized", result="scalar", settlement_value=0.37)
    assert scalar.payout("yes") == 0.37 and scalar.payout("no") == 0.63


def test_orderbook_trades_and_exchange_status():
    book = M.parse_orderbook(load("kalshi_orderbook_fed"))
    assert book.yes_bids[0] == (0.98, 179335.12) and len(book.yes_bids) == 5
    assert book.yes_asks()[0] == (0.99, 35276.1) and book.no_asks()[0] == (0.02, 179335.12)
    assert book.top(2)["yes_bids"] == [(0.98, 179335.12), (0.97, 464103.93)]
    trades, cursor = M.parse_trades(load("kalshi_trades"))
    assert len(trades) == 5 and trades[0].yes_price == 0.98 and trades[0].count == 222.0 and cursor
    assert trades[0].taker_side == "no" and trades[0].created_time.year == 2026
    st = M.parse_exchange_status(load("kalshi_exchange_status"))
    assert st == {"exchange_active": True, "trading_active": True}


@pytest.mark.parametrize("bad", [None, [], "x", {"market": None}, {"market": {"ticker": ""}}])
def test_bad_answers_raise_data_error(bad):
    with pytest.raises(M.DataError):
        M.parse_market_answer(bad)


def test_list_parsers_skip_broken_rows_but_need_a_list():
    rows, _ = M.parse_markets({"markets": [{"ticker": "A-1"}, {"no": "ticker"}, "junk"]})
    assert [m.ticker for m in rows] == ["A-1"]
    for fn in (M.parse_markets, M.parse_events, M.parse_series_list):
        with pytest.raises(M.DataError):
            fn({"something": "else"})


def test_number_helpers():
    assert M.price("0.6500") == 0.65 and M.price("") is None and M.price("abc") is None and M.price(True) is None
    assert M.bid_price("0.0000") is None and M.ask_price("1.0000") is None and M.ask_price("0.4") == 0.4
    assert M.when("2026-12-09T18:55:00Z") == datetime(2026, 12, 9, 18, 55, tzinfo=UTC)
    assert M.when(0) == datetime(1970, 1, 1, tzinfo=UTC) and M.when("nope") is None


# ---------------------------------------------------------------------------------------------- Alpaca and Polymarket parsers
def test_alpaca_contract_from_the_docs():
    rows, token = M.parse_alpaca_contracts(load("alpaca_contract"))
    m = rows[0]
    assert m.ticker == "KXNFL4QSPREAD-26NOV30CARTB-CAR11" and m.event_ticker == "KXNFL4QSPREAD-26NOV30CARTB"
    assert m.series_ticker == "KXNFL4QSPREAD" and m.category == "Sports" and m.status == "active" and m.is_open
    assert m.close_time == datetime(2026, 12, 3, 1, 15, tzinfo=UTC) and m.source == "alpaca"
    assert m.yes_ask is None and "Carolina wins" in m.rules_primary and token == ""


def test_alpaca_list_wrappers():
    one = load("alpaca_contract")
    for payload, key in (([one], ""), ({"contracts": [one], "next_page_token": "abc"}, "abc"),
                         ({"event_contracts": [one]}, ""), ({"data": [one]}, "")):
        rows, token = M.alpaca_rows(payload, "contracts")
        assert rows[0]["symbol"] == one["symbol"] and token == key
    rows, _ = M.alpaca_rows({"quotes": {"KXFED-26DEC-T4.00": {"bp": 0.98}}}, "quotes")
    assert rows == [{"symbol": "KXFED-26DEC-T4.00", "bp": 0.98}]
    with pytest.raises(M.DataError):
        M.alpaca_rows({"nothing": 1})


def test_polymarket_markets_and_events():
    rows = M.parse_poly_markets(load("polymarket_markets"))
    p = rows[0]
    assert p.question.startswith("Will there be no change in Fed interest rates")
    assert p.outcomes == ["Yes", "No"] and p.prices == [0.0125, 0.9875] and p.yes_price == 0.0125
    assert p.volume_24h > 0 and p.active and not p.closed and p.as_dict()["url"].startswith("https://polymarket.com/")
    ev = M.parse_poly_events(load("polymarket_events"))
    assert ev and ev[0].event_title == "How many Fed rate cuts in 2026?"
    assert ev[0].question == "Will no Fed rate cuts happen in 2026?"


# ---------------------------------------------------------------------------------------------- HTTP
def test_retries_after_429_then_succeeds():
    ft = FakeTime()
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "3"})
        return httpx.Response(200, json={"ok": True})

    async def go():
        src = JsonSource("Test", "https://example.test", Limiter("Test", 0.2, clock=ft.clock, wall=ft.wall,
                                                                 sleep=ft.sleep), client=mock_client(handler),
                         sleep=ft.sleep, wall=ft.wall)
        return await src.get("/x"), src

    out, src = asyncio.run(go())
    assert out == {"ok": True} and len(calls) == 2
    assert sum(ft.slept) >= 3  # waited as long as the host asked
    assert src.health["limited"] == 1 and src.health["error"] is None


def test_5xx_is_retried_and_4xx_explains_itself():
    ft = FakeTime()
    seen = []

    def handler(request):
        seen.append(request.url.path)
        if request.url.path == "/flaky" and len(seen) < 3:
            return httpx.Response(503)
        if request.url.path == "/bad":
            return httpx.Response(422, json={"message": "qty must be whole"})
        return httpx.Response(200, json=[1])

    async def go():
        src = JsonSource("Test", "https://example.test", Limiter("Test", 0.1, clock=ft.clock, wall=ft.wall,
                                                                 sleep=ft.sleep), client=mock_client(handler),
                         sleep=ft.sleep, wall=ft.wall)
        ok = await src.get("/flaky")
        with pytest.raises(M.DataError, match="HTTP 422: qty must be whole"):
            await src.get("/bad")
        return ok

    assert asyncio.run(go()) == [1] and seen.count("/flaky") == 3


def test_a_long_429_is_not_waited_for():
    ft = FakeTime()

    def handler(request):
        return httpx.Response(429, headers={"Retry-After": "120"})

    async def go():
        src = JsonSource("Kalshi", "https://example.test", Limiter("Kalshi", 0.1, clock=ft.clock, wall=ft.wall,
                                                                   sleep=ft.sleep), client=mock_client(handler),
                         sleep=ft.sleep, wall=ft.wall)
        with pytest.raises(M.RateLimited, match="too many requests"):
            await src.get("/x")
        with pytest.raises(M.RateLimited):  # the limiter now holds every call back
            await src.get("/x", max_wait=5)

    asyncio.run(go())


def test_timeouts_and_unreachable_hosts():
    ft = FakeTime()

    def handler(request):
        raise httpx.ConnectTimeout("slow", request=request)

    async def go():
        src = JsonSource("Kalshi", "https://example.test", Limiter("Kalshi", 0.1, clock=ft.clock, wall=ft.wall,
                                                                   sleep=ft.sleep), client=mock_client(handler),
                         sleep=ft.sleep, wall=ft.wall, retries=2)
        with pytest.raises(M.DataError, match="didn't answer"):
            await src.get("/x")
        return src

    src = asyncio.run(go())
    assert src.health["calls"] == 3 and src.health["error"]


# ---------------------------------------------------------------------------------------------- clients
def kalshi_with(handler, ft=None) -> KalshiPublic:
    ft = ft or FakeTime()
    return KalshiPublic(client=mock_client(handler), clock=ft.clock, wall=ft.wall, sleep=ft.sleep)


def test_kalshi_paths_and_params():
    seen = []

    def handler(request):
        seen.append((request.url.path, dict(request.url.params)))
        path = request.url.path
        if path.endswith("/orderbook"):
            return httpx.Response(200, json=load("kalshi_orderbook_fed"))
        if path.endswith("/markets/KXFED-26DEC-T4.00"):
            return httpx.Response(200, json=load("kalshi_market_fed"))
        if path.endswith("/series/KXFED"):
            return httpx.Response(200, json=load("kalshi_series_fed"))
        if path.endswith("/exchange/status"):
            return httpx.Response(200, json=load("kalshi_exchange_status"))
        if path.endswith("/markets/trades"):
            return httpx.Response(200, json=load("kalshi_trades"))
        return httpx.Response(404)

    async def go():
        k = kalshi_with(handler)
        m = await k.market("kxfed-26dec-t4.00")
        b = await k.orderbook("KXFED-26DEC-T4.00", depth=5)
        s = await k.series("KXFED")
        st = await k.exchange_status()
        t = await k.trades("KXFED-26DEC-T4.00", limit=5)
        with pytest.raises(M.DataError, match="isn't a Kalshi"):
            await k.market("../../etc")
        return m, b, s, st, t

    m, b, s, st, t = asyncio.run(go())
    assert m.ticker == "KXFED-26DEC-T4.00" and b.yes_bids and s.ticker == "KXFED" and st["trading_active"] and t
    prefix = KALSHI.split("api.elections.kalshi.com")[1]
    assert seen[0][0] == f"{prefix}/markets/KXFED-26DEC-T4.00"
    assert seen[1] == (f"{prefix}/markets/KXFED-26DEC-T4.00/orderbook", {"depth": "5"})
    assert seen[4][1] == {"ticker": "KXFED-26DEC-T4.00", "limit": "5"}


def test_kalshi_cursor_paging_is_capped():
    pages = []

    def handler(request):
        params = dict(request.url.params)
        pages.append(params)
        n = len(pages)
        ev = {"event_ticker": f"KXTEST-{n}", "series_ticker": "KXTEST", "category": "Economics", "title": f"E{n}"}
        return httpx.Response(200, json={"events": [ev], "cursor": f"c{n}"})

    async def go():
        return await kalshi_with(handler).events(status="open", nested=True, max_pages=3)

    events = asyncio.run(go())
    assert [e.event_ticker for e in events] == ["KXTEST-1", "KXTEST-2", "KXTEST-3"]
    assert pages[0] == {"status": "open", "with_nested_markets": "true", "limit": "200"}
    assert pages[1]["cursor"] == "c1" and pages[2]["cursor"] == "c2"


def test_kalshi_stops_on_an_empty_or_repeated_cursor():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json={"markets": [{"ticker": f"A-{len(calls)}"}], "cursor": "same"})

    async def go():
        return await kalshi_with(handler).markets(status="open", max_pages=10)

    assert len(asyncio.run(go())) == 2 and len(calls) == 2


def test_markets_by_ticker_asks_in_chunks():
    asked = []

    def handler(request):
        tickers = request.url.params["tickers"].split(",")
        asked.append(tickers)
        return httpx.Response(200, json={"markets": [{"ticker": t, "status": "active"} for t in tickers]})

    async def go():
        return await kalshi_with(handler).markets_by_ticker([f"KXT-{i}" for i in range(45)] + ["KXT-0"])

    got = asyncio.run(go())
    assert len(got) == 45 and [len(a) for a in asked] == [20, 20, 5]


def test_polymarket_only_reads():
    methods = []

    def handler(request):
        methods.append((request.method, request.url.host, request.url.path))
        if request.url.path == "/events":
            return httpx.Response(200, json=load("polymarket_events"))
        return httpx.Response(200, json=load("polymarket_markets"))

    async def go():
        ft = FakeTime()
        p = PolymarketPublic(client=mock_client(handler), clock=ft.clock, wall=ft.wall, sleep=ft.sleep)
        return await p.top_markets(50), await p.events("fed")

    top, ev = asyncio.run(go())
    assert top[0].yes_price == 0.0125 and ev
    assert methods == [("GET", "gamma-api.polymarket.com", "/markets"), ("GET", "gamma-api.polymarket.com", "/events")]


def test_alpaca_discovery_follows_page_tokens_with_the_paper_keys():
    seen = []
    one = load("alpaca_contract")

    def handler(request):
        seen.append((request.url.host, request.url.path, dict(request.url.params), request.headers.get("APCA-API-KEY-ID")))
        if "page_token" not in request.url.params:
            return httpx.Response(200, json={"contracts": [one], "next_page_token": "p2"})
        return httpx.Response(200, json={"contracts": [{**one, "symbol": "KXNFL4QSPREAD-26NOV30CARTB-CAR7"}]})

    async def go():
        ft = FakeTime()
        d = AlpacaEventData("PKTEST", "secret", client=mock_client(handler), clock=ft.clock, wall=ft.wall,
                            sleep=ft.sleep)
        return await d.contracts(["KXNFL4QSPREAD-26NOV30CARTB"])

    rows = asyncio.run(go())
    assert [m.ticker for m in rows] == ["KXNFL4QSPREAD-26NOV30CARTB-CAR11", "KXNFL4QSPREAD-26NOV30CARTB-CAR7"]
    assert seen[0][:2] == ("data.alpaca.markets", "/v1/event_contracts/contracts") and seen[0][3] == "PKTEST"
    assert seen[0][2] == {"event_symbols": "KXNFL4QSPREAD-26NOV30CARTB"} and seen[1][2]["page_token"] == "p2"


# ---------------------------------------------------------------------------------------------- the market index
class FakeKalshi:
    """Answers like Kalshi from the fixtures: the light event list, then each series' events with markets."""

    def __init__(self, now):
        self.now = now
        self.calls = []

    async def events(self, status="open", series_ticker="", nested=False, max_pages=10, limit=200):
        self.calls.append((series_ticker, nested))
        if not series_ticker:
            light = [M.Event("KXFED-26DEC", "KXFED", "Fed decision", category="Economics"),
                     M.Event("KXCPI-26DEC", "KXCPI", "CPI in December", category="Economics"),
                     M.Event("KXNBA-26DEC08", "KXNBA", "NBA game", category="Sports")]
            return light
        if series_ticker == "KXFED":
            ev, _ = M.parse_events(load("kalshi_events_fed"))
            m = M.parse_market_answer(load("kalshi_market_fed"))
            m.category, m.event_title = "Economics", ev[0].title
            ev[0].markets.append(m)
            return ev
        if series_ticker == "KXCPI":
            close = self.now + timedelta(days=3)
            e = M.Event("KXCPI-26DEC", "KXCPI", "CPI in December", category="Economics")
            e.markets = [M.Market(ticker="KXCPI-26DEC-T0.3", event_ticker="KXCPI-26DEC", title="CPI above 0.3%?",
                                  status="active", yes_bid=0.4, yes_ask=0.43, no_bid=0.57, no_ask=0.6,
                                  volume_24h=900, close_time=close),
                         M.Market(ticker="KXCPI-26DEC-T9.9", event_ticker="KXCPI-26DEC", status="finalized",
                                  result="no", close_time=self.now - timedelta(days=1)),
                         M.Market(ticker="KXMVECOMBO-1", event_ticker="KXCPI-26DEC", status="active", combo=True)]
            return [e]
        return []


def test_index_refresh_filters_categories_and_saves(ctx):
    now = datetime(2026, 12, 8, 12, tzinfo=UTC)
    idx = MarketIndex(ctx.db, now=lambda: now)
    k = FakeKalshi(now)
    stats = asyncio.run(idx.refresh(k, ["economics"]))
    assert stats["events"] == 3 and stats["in_categories"] == 2 and stats["error"] is None
    assert ("KXNBA", True) not in k.calls and ("KXFED", True) in k.calls
    assert set(idx.markets) == {"KXFED-26DEC-T2.75", "KXFED-26DEC-T3.00", "KXFED-26DEC-T4.00", "KXCPI-26DEC-T0.3"}
    assert "Sports" in idx.categories() and "Economics" in idx.categories()
    rows = idx.event_rows(category="Economics")
    assert [r["event_ticker"] for r in rows][0] == "KXFED-26DEC"  # the most traded first
    assert idx.event_rows(query="cpi december")[0]["event_ticker"] == "KXCPI-26DEC"
    assert idx.event_rows(category="Sports") == []
    markets = idx.event_markets("KXFED-26DEC")
    assert [m.floor_strike for m in markets] == [2.75, 3.0, 4.0]
    # a fresh index loads the open markets back from the database
    again = MarketIndex(ctx.db, now=lambda: now)
    assert again.load() == 4 and again.get("KXFED-26DEC-T4.00").yes_ask == 0.99
    assert again.get("KXCPI-26DEC-T9.9").result == "no"  # closed ones stay readable, out of memory
    assert ctx.db.scalar("SELECT COUNT(*) FROM pm_markets WHERE ticker LIKE 'KXMVE%'") == 0


def test_index_quote_updates(ctx):
    now = datetime(2026, 12, 8, 12, tzinfo=UTC)
    idx = MarketIndex(ctx.db, now=lambda: now)
    asyncio.run(idx.refresh(FakeKalshi(now), ["Economics"]))
    fresh = M.Market(ticker="KXCPI-26DEC-T0.3", event_ticker="KXCPI-26DEC", status="active", yes_bid=0.5,
                     yes_ask=0.52, no_bid=0.48, no_ask=0.5, volume_24h=1500, close_time=now + timedelta(days=3))
    done = M.Market(ticker="KXFED-26DEC-T4.00", event_ticker="KXFED-26DEC", status="finalized", result="yes")
    idx.update_quotes({fresh.ticker: fresh, done.ticker: done})
    assert idx.markets["KXCPI-26DEC-T0.3"].yes_ask == 0.52 and idx.markets["KXCPI-26DEC-T0.3"].title == "CPI above 0.3%?"
    assert "KXFED-26DEC-T4.00" not in idx.markets
    row = ctx.db.query_one("SELECT * FROM pm_markets WHERE ticker = 'KXFED-26DEC-T4.00'")
    assert row["status"] == "finalized" and row["result"] == "yes" and row["title"].startswith("Will the upper")


def test_index_stops_after_a_rate_limit(ctx):
    now = datetime(2026, 12, 8, 12, tzinfo=UTC)

    class Busy(FakeKalshi):
        async def events(self, status="open", series_ticker="", nested=False, max_pages=10, limit=200):
            if series_ticker:
                self.calls.append(series_ticker)
                raise M.RateLimited("Kalshi says too many requests - waiting 30 s")
            return await super().events(status, series_ticker, nested, max_pages, limit)

    k = Busy(now)
    stats = asyncio.run(MarketIndex(ctx.db, now=lambda: now).refresh(k, ["Economics"]))
    assert "too many requests" in stats["error"] and len(k.calls) == 2  # the light list, then one series


def test_category_names():
    assert norm_category("Tech & Science") == "science and technology" == norm_category("Science and Technology")
    assert norm_category("Climate & Weather") == "climate and weather"
    assert in_categories("Economics", ["economics", "Politics"]) and not in_categories("Sports", ["Economics"])
    assert not in_categories("", ["Economics"])
