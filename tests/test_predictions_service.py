"""Prediction markets service and API, end to end with fake Kalshi / Alpaca / Pro AI (offline): paper orders through
the risk checks on the built-in desk and on the Alpaca paper account, live mode switching them off, settlement,
news matching, Pro AI signals in watch / review / auto mode, resolutions and the scoreboard, and the endpoints."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from newstrader.llm.client import ChatResult
from newstrader.predictions import models as M
from newstrader.predictions.orders import OrderRejected
from newstrader.predictions.service import PredictionService, Refused
from newstrader.sources.base import NewsItem
from newstrader.trading import live_guard

NOW = datetime(2026, 12, 8, 17, 0, tzinfo=UTC)


def mk(ticker, title="Will the Fed cut?", yes_bid=0.56, yes_ask=0.58, **kw) -> M.Market:
    base = dict(ticker=ticker, event_ticker=ticker.rsplit("-", 1)[0], series_ticker=ticker.split("-")[0],
                title=title, status="active", yes_bid=yes_bid, yes_ask=yes_ask,
                no_bid=round(1 - yes_ask, 2) if yes_ask else None, no_ask=round(1 - yes_bid, 2) if yes_bid else None,
                volume_24h=5000, close_time=NOW + timedelta(days=2), category="Economics",
                rules_primary="If the Federal Reserve cuts rates, the market resolves to Yes.")
    base.update(kw)
    return M.Market(**base)


class FakeKalshi:
    def __init__(self, markets: list[M.Market]):
        self.m = {x.ticker: x for x in markets}
        self.calls = []

    def set(self, ticker, **kw):
        for k, v in kw.items():
            setattr(self.m[ticker], k, v)

    def _copy(self, t):
        x = self.m[t]
        return M.Market(**{k: getattr(x, k) for k in x.__dataclass_fields__})

    async def market(self, ticker):
        self.calls.append(("market", ticker))
        if ticker not in self.m:
            raise M.DataError("Kalshi answered HTTP 404")
        return self._copy(ticker)

    async def markets_by_ticker(self, tickers):
        self.calls.append(("markets", tuple(tickers)))
        return {t: self._copy(t) for t in tickers if t in self.m}

    async def orderbook(self, ticker, depth=5):
        return M.OrderBook(yes_bids=[(0.56, 100.0)], no_bids=[(0.42, 50.0)])

    async def events(self, status="open", series_ticker="", nested=False, max_pages=10, limit=200):
        self.calls.append(("events", series_ticker))
        by_event: dict[str, M.Event] = {}
        for x in self.m.values():
            e = by_event.setdefault(x.event_ticker, M.Event(x.event_ticker, x.series_ticker, x.title,
                                                            category=x.category))
            if nested and x.series_ticker == series_ticker:
                e.markets.append(self._copy(x.ticker))
        if series_ticker:
            return [e for e in by_event.values() if e.series_ticker == series_ticker]
        return list(by_event.values())

    async def close(self):
        pass


class FakePoly:
    async def top_markets(self, limit=100):
        return [M.PolyMarket(id="1", question="Will the Fed cut rates in December 2026?", slug="fed-dec",
                             outcomes=["Yes", "No"], prices=[0.6, 0.4])]

    async def close(self):
        pass


class FakeAlpaca:
    """Stands in for AlpacaPredictionBroker (records what would be sent)."""

    kind = "alpaca"
    label = "Alpaca paper account"

    def __init__(self, key, secret, is_live):
        self.key, self.secret, self.is_live = key, secret, is_live
        self.sent = []
        self.pos: list[dict] = []
        self.acts: list[dict] = []

    async def place(self, req, market=None):
        if self.is_live():
            raise OrderRejected("live!")
        self.sent.append(req)
        return {"id": f"alp-{len(self.sent)}", "client_order_id": req.client_order_id, "ticker": req.ticker,
                "side": req.side, "outcome": req.outcome, "qty": float(req.qty), "filled_qty": float(req.qty),
                "filled_avg_price": market.ask(req.outcome), "limit_price": req.limit_price,
                "time_in_force": req.time_in_force, "status": "filled", "submitted_at": "2026-12-08T17:00:00Z",
                "filled_at": "2026-12-08T17:00:01Z", "updated_at": "2026-12-08T17:00:01Z", "reason": ""}

    async def cancel(self, order_id):
        self.sent.append(("cancel", order_id))

    async def orders(self, status="all", after=None, limit=500):
        return []

    async def open_orders(self):
        return []

    async def positions(self):
        return self.pos

    async def account(self):
        return {"cash": 5000.0, "buying_power": 5000.0}

    async def activities(self, after=None, pages=3):
        return self.acts

    async def close(self):
        pass


class FakeEngine:
    def __init__(self, answers):
        self.answers = list(answers)
        self.asked = []

    async def ask_json(self, system, user, schema, name="answer", max_tokens=600, timeout_s=None):
        self.asked.append(user)
        return ChatResult(text=json.dumps(self.answers.pop(0)), finish_reason="stop")


class FakePro:
    name = "pro_ai"

    def __init__(self, answers=(), ready=True):
        self.settings = SimpleNamespace(enabled=True)
        self.ready = ready
        self.message = "starting"
        self.model_key = "test-model"
        self.engine = FakeEngine(answers)

    def live_waiting(self):
        return False


FED = "KXFED-26DEC-T3.75"
CPI = "KXCPI-26DEC-T0.3"


@pytest.fixture
def svc(ctx):
    ctx.config.update({"predictions": {"enabled": True}})
    k = FakeKalshi([mk(FED, "Will the upper bound of the federal funds rate be above 3.75% after the Fed's December "
                            "meeting?"),
                    mk(CPI, "Will CPI rise more than 0.3% in December?", yes_bid=0.30, yes_ask=0.32,
                       rules_primary="If the BLS consumer price index rises more than 0.3%, it resolves to Yes.")])
    s = PredictionService(ctx, kalshi=k, poly=FakePoly(), alpaca_factory=FakeAlpaca, now=lambda: NOW)
    ctx.services["predictions"] = s
    asyncio.run(s.refresh_index())
    return s


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------------------------- the built-in desk
def test_off_by_default_means_no_calls(ctx):
    k = FakeKalshi([mk(FED)])
    s = PredictionService(ctx, kalshi=k, poly=FakePoly(), now=lambda: NOW)
    for step in (s.refresh_index, s.desk_tick, s.settle_tick, s.news_step, s.ai_step):
        run(s.run_step("x", step))
    assert k.calls == [] and s.summary()["state"] == "off"
    s.offer_news(NewsItem("rss", "rss", "Reuters", "1", "Fed cuts rates"))
    assert not s.news
    with pytest.raises(Refused, match="off"):
        run(s.place({"ticker": FED, "outcome": "yes", "qty": 1, "limit_price": 0.58}))


def test_index_and_desk_kind(svc):
    assert set(svc.index.markets) == {FED, CPI} and svc.desk_kind() == "simulator"
    assert svc.summary()["desk_label"] == "Built-in prediction paper desk"
    assert svc.index.event_rows("Economics")


def test_ticket_order_fills_on_the_built_in_desk(svc):
    pre = run(svc.preview({"ticker": FED, "outcome": "yes", "qty": 10, "limit_price": 0.60}))
    assert pre["ok"] and pre["ticket"]["fills_at"] == 0.58 and pre["ticket"]["total"] == 6.0
    assert pre["fill"].startswith("Fills now at $0.58") and pre["ticket"]["break_even_pct"] == 60.0
    out = run(svc.place({"ticker": FED, "outcome": "yes", "qty": 10, "limit_price": 0.60}))
    assert out["order"]["status"] == "filled" and out["order"]["filled_avg_price"] == 0.58
    assert out["desk"] == "Built-in prediction paper desk"
    row = svc.ctx.db.query_one("SELECT * FROM pm_orders")
    assert row["origin"] == "manual" and row["client_order_id"].startswith("nt-pm-")
    p = run(svc.portfolio())
    pos = p["positions"][0]
    assert (pos["qty"], pos["cost"], pos["bid"]) == (10, 6.0, 0.56)
    assert pos["value"] == 5.4 and pos["pnl"] == -0.6  # sold now: 10 x 0.56 - 0.20 fee, minus 6.00 paid
    assert p["account"]["cash"] == 994.0 and p["totals"]["exposure"] == 6.0


def test_risk_refusals_carry_their_checks(svc):
    with pytest.raises(Refused) as e:
        run(svc.place({"ticker": FED, "outcome": "yes", "qty": 50, "limit_price": 0.58}))
    assert "per-trade limit" in str(e.value)
    assert any(c["name"] == "Per-trade limit" and not c["passed"] for c in e.value.verdict.as_dict()["checks"])
    with pytest.raises(OrderRejected, match="Whole contracts"):
        run(svc.place({"ticker": FED, "outcome": "yes", "qty": 1.5, "limit_price": 0.58}))
    with pytest.raises(OrderRejected, match="Only limit orders"):
        run(svc.place({"ticker": FED, "outcome": "yes", "qty": 1, "limit_price": 0.58, "type": "market"}))
    pre = run(svc.preview({"ticker": FED, "outcome": "yes", "qty": 1, "limit_price": 1.5}))
    assert not pre["ok"] and "between $0.01 and $0.99" in pre["reason"]


def test_kill_switch_blocks_buys_but_not_sells(svc):
    run(svc.place({"ticker": FED, "outcome": "yes", "qty": 5, "limit_price": 0.58}))
    svc.ctx.state.engage_kill_switch("test")
    with pytest.raises(Refused, match="kill switch"):
        run(svc.place({"ticker": CPI, "outcome": "yes", "qty": 5, "limit_price": 0.32}))
    out = run(svc.sell(FED))
    assert out["order"]["status"] == "filled" and out["order"]["filled_avg_price"] == 0.56


def test_live_mode_switches_prediction_orders_off(svc, monkeypatch):
    monkeypatch.setattr(svc.ctx.state, "_live_armed", True)
    with pytest.raises(Refused, match="paper only"):
        run(svc.place({"ticker": FED, "outcome": "yes", "qty": 1, "limit_price": 0.58}))
    assert svc.summary()["state"] == "live"


def test_waiting_order_fills_and_market_settles_in_the_desk_tick(svc):
    out = run(svc.place({"ticker": FED, "outcome": "yes", "qty": 10, "limit_price": 0.50, "time_in_force": "gtc"}))
    assert out["order"]["status"] == "new"
    svc.kalshi.set(FED, yes_bid=0.48, yes_ask=0.50)
    run(svc.desk_tick())
    assert svc.ctx.db.query_one("SELECT status, filled_avg_price FROM pm_orders") == {"status": "filled",
                                                                                     "filled_avg_price": 0.5}
    svc.kalshi.set(FED, status="finalized", result="yes")
    run(svc.desk_tick())
    st = svc.ctx.db.query_one("SELECT * FROM pm_settlements")
    assert st["payout"] == 10.0 and st["pnl"] == pytest.approx(10 - 5.2) and st["result"] == "yes"
    assert run(svc.portfolio())["positions"] == []


def test_cancel_and_reset(svc):
    out = run(svc.place({"ticker": FED, "outcome": "no", "qty": 2, "limit_price": 0.30}))
    run(svc.cancel(out["order"]["id"]))
    assert svc.ctx.db.scalar("SELECT status FROM pm_orders") == "canceled"
    with pytest.raises(PermissionError):
        svc.reset_desk("nope")
    assert svc.reset_desk("RESET")["cash"] == 1000.0


# ---------------------------------------------------------------------------------------------- Alpaca (paper only)
@pytest.fixture
def alpaca_svc(svc):
    svc.ctx.keys.update({"ALPACA_PAPER_API_KEY": "PKPAPER", "ALPACA_PAPER_SECRET_KEY": "paper-secret",
                         "ALPACA_LIVE_API_KEY": "AKLIVE", "ALPACA_LIVE_SECRET_KEY": "live-secret"})
    svc.ctx.services["trader"] = SimpleNamespace(broker_kind="alpaca")
    return svc


def test_alpaca_desk_gets_only_the_paper_keys(alpaca_svc):
    b = alpaca_svc.get_broker()
    assert alpaca_svc.desk_kind() == "alpaca" and isinstance(b, FakeAlpaca)
    assert (b.key, b.secret) == ("PKPAPER", "paper-secret")
    out = run(alpaca_svc.place({"ticker": FED, "outcome": "no", "qty": 3, "limit_price": 0.44}))
    assert out["order"]["status"] == "filled" and b.sent[0].outcome == "no"
    row = alpaca_svc.ctx.db.query_one("SELECT * FROM pm_orders WHERE book = 'alpaca'")
    assert row["broker_order_id"] == "alp-1" and row["fees"] == 0.06 and row["origin"] == "manual"


def test_alpaca_in_live_mode_sends_nothing(alpaca_svc):
    live_guard.arm_live_trading(alpaca_svc.ctx.state, alpaca_svc.ctx.keys.keys, True, live_guard.CONFIRM_PHRASE)
    b = alpaca_svc.get_broker()
    with pytest.raises(Refused, match="paper only"):
        run(alpaca_svc.place({"ticker": FED, "outcome": "yes", "qty": 1, "limit_price": 0.58}))
    assert b.sent == [] and b.is_live() is True


def test_simulator_setting_keeps_the_built_in_desk(alpaca_svc):
    alpaca_svc.ctx.config.update({"predictions": {"desk": "simulator"}})
    assert alpaca_svc.desk_kind() == "simulator"


def test_alpaca_settlement_from_account_activities(alpaca_svc):
    run(alpaca_svc.place({"ticker": FED, "outcome": "yes", "qty": 10, "limit_price": 0.58}))
    b = alpaca_svc.get_broker()
    b.acts = [{"id": "nta-1", "type": "NTA", "ticker": FED, "qty": 10.0, "net_amount": 10.0, "per_share": 1.0,
               "description": "Event contract settlement", "date": NOW},
              {"id": "nta-2", "type": "NTA", "ticker": "SOMETHINGELSE", "qty": 1.0, "net_amount": 3.0,
               "per_share": 3.0, "description": "", "date": NOW}]
    assert run(alpaca_svc.settle_tick())["settlements"] == 1
    st = alpaca_svc.ctx.db.query_one("SELECT * FROM pm_settlements")
    assert st["payout"] == 10.0 and st["cost"] == 6.0 and st["pnl"] == 4.0 and st["source"] == "alpaca activity"
    run(alpaca_svc.settle_tick())
    assert alpaca_svc.ctx.db.scalar("SELECT COUNT(*) FROM pm_settlements") == 1  # recorded once


# ---------------------------------------------------------------------------------------------- news and Pro AI
def news(title="Fed's Powell signals a December rate cut", body=""):
    return NewsItem("rss-reuters", "rss", "Reuters", title[:20], title, body=body)


def test_news_is_matched_without_pro_ai(svc):
    svc.offer_news(news())
    run(svc.news_step())
    rows = svc.news_matches()
    assert rows and rows[0]["markets"][0]["ticker"] == FED and "Fed" in rows[0]["markets"][0]["why"]
    assert svc.ai_status() == {"available": False, "why": svc.ai_status()["why"]}
    assert "need Pro AI" in svc.ai_status()["why"] and not svc.ai_jobs
    card = run(svc.market_card(FED))
    assert card["news"][0]["news_title"].startswith("Fed's Powell") and card["polymarket"]["yes_price"] == 0.6
    assert card["orderbook"]["yes_asks"][0] == (0.58, 50.0)


def answer(p, conf=70):
    return {"bull_case": "Cooling inflation.", "bear_case": "Sticky wages.", "reasoning": "A cut looks likely.",
            "probability": p, "confidence": conf}


def test_watch_mode_records_signals_and_readings(svc):
    svc.ctx.services["pro_ai"] = FakePro([answer(0.75)])
    svc.offer_news(news())
    run(svc.news_step())
    run(svc.ai_step())
    sig = svc.signals("signal")[0]
    assert sig["ai_prob"] == 0.75 and sig["market_prob"] == 0.57 and sig["side"] == "yes"
    assert sig["edge_points"] == 15.0 and sig["action"] == "watch" and sig["headline"] == "AI thinks 75%, market says 57%"
    assert svc.ctx.db.scalar("SELECT COUNT(*) FROM pm_orders") == 0
    asked = svc.ctx.services["pro_ai"].engine.asked[0]
    assert "Fed's Powell signals" in asked and "$0.58 for Yes" in asked
    svc.offer_news(news())  # the same story again isn't asked twice
    run(svc.news_step())
    assert not svc.ai_jobs


def test_small_edges_are_only_readings(svc):
    svc.ctx.services["pro_ai"] = FakePro([answer(0.62)])
    svc.offer_news(news())
    run(svc.news_step())
    run(svc.ai_step())
    r = svc.signals("reading")[0]
    assert r["edge_points"] == 2.0 and r["action"] == "none" and "needs 8+" in r["action_reason"]
    assert svc.signals("signal") == []


def test_review_mode_and_approve(svc):
    svc.ctx.config.update({"predictions": {"mode": "review"}})
    svc.ctx.services["pro_ai"] = FakePro([answer(0.20)])
    svc.offer_news(news())
    run(svc.news_step())
    run(svc.ai_step())
    sig = svc.signals("signal")[0]
    assert sig["side"] == "no" and sig["action"] == "review" and sig["review_status"] == "pending"
    out = run(svc.approve(sig["id"]))
    o = out["order"]
    assert o["outcome"] == "no" and o["status"] == "filled" and o["filled_avg_price"] == 0.44
    assert o["qty"] == 54  # $25 per trade / (0.44 + 0.02)
    sig = svc.signals("signal")[0]
    assert sig["review_status"] == "approved" and sig["action"] == "bought" and sig["order_id"]
    with pytest.raises(Refused, match="already handled"):
        run(svc.approve(sig["id"]))


def test_approve_refuses_when_the_edge_is_gone(svc):
    svc.ctx.config.update({"predictions": {"mode": "review"}})
    svc.ctx.services["pro_ai"] = FakePro([answer(0.75)])
    svc.offer_news(news())
    run(svc.news_step())
    run(svc.ai_step())
    svc.kalshi.set(FED, yes_bid=0.78, yes_ask=0.80)
    with pytest.raises(Refused, match="edge is gone"):
        run(svc.approve(svc.signals("signal")[0]["id"]))


def resolved_history(svc, n=30, ai_better=True):
    for i in range(n):
        svc.ctx.db.insert("pm_signals", {
            "created_at": "2026-11-01T00:00:00Z", "kind": "signal", "ticker": f"KXOLD-{i}", "category": "Economics",
            "ai_prob": 0.8 if ai_better else 0.2, "market_prob": 0.6, "side": "yes", "yes_ask": 0.61, "no_ask": 0.41,
            "status": "resolved", "outcome_value": 1.0})


def test_auto_mode_stays_review_until_the_scoreboard_unlocks_it(svc):
    svc.ctx.config.update({"predictions": {"mode": "auto"}})
    resolved_history(svc, 29)
    mode, why = svc.effective_mode()
    assert mode == "review" and "29 so far" in why
    svc.ctx.services["pro_ai"] = FakePro([answer(0.75)])
    svc.offer_news(news())
    run(svc.news_step())
    run(svc.ai_step())
    sig = svc.signals("signal")[0]
    assert sig["action"] == "review" and "29 so far" in sig["action_reason"]
    assert svc.ctx.db.scalar("SELECT COUNT(*) FROM pm_orders") == 0


def test_auto_mode_trades_within_the_hard_limits_once_unlocked(svc):
    svc.ctx.config.update({"predictions": {"mode": "auto"}})
    resolved_history(svc, 30)
    svc._auto = (-1e9, (False, ""))
    assert svc.effective_mode() == ("auto", "")
    svc.ctx.services["pro_ai"] = FakePro([answer(0.75), answer(0.75)])
    svc.offer_news(news())
    run(svc.news_step())
    run(svc.ai_step())
    sig = svc.signals("signal")[0]
    assert sig["action"] == "bought"
    o = svc.ctx.db.query_one("SELECT * FROM pm_orders")
    assert o["origin"] == "auto" and o["time_in_force"] == "ioc" and o["qty"] == 41  # $25 / (0.58 + 0.02)
    # the kill switch stops the next one
    svc.ctx.state.engage_kill_switch("test")
    svc.offer_news(news("Fed officials say a rate cut in December is on the table"))
    run(svc.news_step())
    run(svc.ai_step())
    blocked = svc.signals("signal")[0]
    assert blocked["action"] == "blocked" and "kill switch" in blocked["action_reason"]


def test_resolution_scores_the_ai_and_the_market(svc):
    svc.ctx.services["pro_ai"] = FakePro([answer(0.75)])
    svc.offer_news(news())
    run(svc.news_step())
    run(svc.ai_step())
    svc.kalshi.set(FED, status="finalized", result="yes", close_time=NOW - timedelta(hours=1))
    svc.index.markets[FED].close_time = NOW - timedelta(hours=1)
    assert run(svc.resolve_signals()) == 1
    r = svc.signals("signal")[0]
    assert r["status"] == "resolved" and r["outcome_value"] == 1.0
    assert r["brier_ai"] == pytest.approx(0.0625) and r["brier_market"] == pytest.approx(0.1849)
    board = svc.scoreboard()
    assert board["signals"]["resolved"] == 1 and board["signals"]["ai_better"] and not board["auto_unlocked"]


def test_pro_ai_not_running_means_no_questions(svc):
    svc.ctx.services["pro_ai"] = FakePro([answer(0.75)], ready=False)
    svc.offer_news(news())
    run(svc.news_step())
    assert not svc.ai_jobs and "isn't running" in svc.ai_status()["why"]


def test_a_bad_ai_answer_is_dropped(svc):
    svc.ctx.services["pro_ai"] = FakePro([{"probability": 72}])
    svc.offer_news(news())
    run(svc.news_step())
    run(svc.ai_step())
    assert svc.ai_stats["failed"] == 1 and svc.signals("all") == []


def test_the_pipeline_offers_news(ctx):
    from newstrader.ai.pipeline import Pipeline

    got = []
    ctx.services["predictions"] = SimpleNamespace(offer_news=got.append)
    p = Pipeline(ctx)
    asyncio.run(p.submit(news()))
    assert got and got[0].title.startswith("Fed's Powell")


# ---------------------------------------------------------------------------------------------- the endpoints
def test_endpoints(client, svc):
    ctx = svc.ctx
    client.app.state.ctx.services["predictions"] = svc
    r = client.get("/api/predictions")
    assert r.status_code == 200 and r.json()["summary"]["enabled"] and r.json()["portfolio"]["desk"] == "simulator"
    assert client.get("/api/predictions/events", params={"category": "Economics"}).json()["events"]
    ev = client.get(f"/api/predictions/events/{FED.rsplit('-', 1)[0]}").json()
    assert ev["markets"][0]["ticker"] == FED
    assert client.get(f"/api/predictions/markets/{FED}").json()["market"]["yes_ask"] == 0.58
    assert client.get("/api/predictions/markets/NOPE-1").status_code == 502
    pre = client.post("/api/predictions/preview", json={"ticker": FED, "outcome": "yes", "qty": 2, "limit_price": 0.58})
    assert pre.json()["ok"]
    bad = client.post("/api/predictions/orders", json={"ticker": FED, "outcome": "yes", "qty": 100,
                                                       "limit_price": 0.58})
    assert bad.status_code == 409 and "per-trade" in bad.json()["detail"]["message"]
    ok = client.post("/api/predictions/orders", json={"ticker": FED, "outcome": "yes", "qty": 2, "limit_price": 0.58})
    assert ok.status_code == 200 and ok.json()["order"]["status"] == "filled"
    assert client.post(f"/api/predictions/positions/{FED}/sell", json={}).json()["order"]["side"] == "sell"
    assert client.post(f"/api/predictions/watchlist/{FED}").json() == {"ok": True}
    assert client.get("/api/predictions/watchlist").json()["watchlist"][0]["ticker"] == FED
    assert client.delete(f"/api/predictions/watchlist/{FED}").json() == {"ok": True}
    assert client.get("/api/predictions/scoreboard").json()["needed"] == 30
    assert client.get("/api/predictions/signals", params={"kind": "all"}).json() == {"signals": []}
    assert client.get("/api/predictions/news").json() == {"news": []}
    assert client.post("/api/predictions/reset", json={"phrase": "x"}).status_code == 403
    assert client.post("/api/predictions/signals/999/approve").status_code == 409
    assert client.get("/api/status").json()["predictions"]["desk"] == "simulator"
    assert ctx.db.scalar("SELECT COUNT(*) FROM pm_orders") == 2


def test_endpoints_need_the_token(client):
    client.headers.pop("X-NT-Token")
    assert client.get("/api/predictions").status_code == 401
