"""Prediction markets: the risk checks (hard limits never skipped, review checks skipped only when approved by hand)
and the settings (off by default, the config migration)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from newstrader.config import AppSettings, ConfigStore, PredictionSettings
from newstrader.predictions.models import Market
from newstrader.predictions.orders import make_request
from newstrader.predictions.risk import HARD, REVIEW, RiskState, check_order

NOW = datetime(2026, 12, 8, 17, 0, tzinfo=UTC)
S = PredictionSettings(enabled=True)


def market(**kw) -> Market:
    base = dict(ticker="KXFED-26DEC-T4.00", event_ticker="KXFED-26DEC", status="active", yes_bid=0.60, yes_ask=0.62,
                no_bid=0.38, no_ask=0.40, volume_24h=5000, close_time=NOW + timedelta(days=2))
    base.update(kw)
    return Market(**base)


def state(**kw) -> RiskState:
    base = dict(enabled=True, cash=1000.0)
    base.update(kw)
    return RiskState(**base)


def verdict(req=None, m=None, st=None, s=S, manual=False):
    req = req or make_request("KXFED-26DEC-T4.00", "buy", "yes", 10, 0.62)
    return check_order(req, market() if m is None else m, s, st or state(), NOW, manual)


def failed(v) -> dict[str, str]:
    return {c.name: c.kind for c in v.checks if not c.passed}


def test_a_normal_buy_passes_everything():
    v = verdict()
    assert v.allowed and failed(v) == {} and v.reason == ""
    assert {c["name"] for c in v.as_dict()["checks"]} >= {"Paper only", "Kill switch", "Per-trade limit", "Liquidity"}


@pytest.mark.parametrize("st,name,why", [
    (dict(live=True), "Paper only", "LIVE"),
    (dict(enabled=False), "Turned on", "off"),
    (dict(killed=True), "Kill switch", "kill switch"),
    (dict(halted=True, halted_reason="Down $600 today"), "Daily loss limit", "Down $600"),
    (dict(exposure=195.0), "Total exposure", "$200.00 total limit"),
    (dict(open_markets=10), "Open positions", "limit 10"),
    (dict(cash=5.0), "Cash", "Not enough paper cash"),
    (dict(held={"KXFED-26DEC-T4.00": {"outcome": "no", "qty": 3}}), "One side per market", "You hold No"),
])
def test_hard_limits_hold_even_when_approved_by_hand(st, name, why):
    for manual in (False, True):
        v = verdict(st=state(**st), manual=manual)
        assert not v.allowed and failed(v).get(name) == HARD and why in v.reason


def test_per_trade_limit_counts_fees():
    ok = verdict(make_request("KXFED-26DEC-T4.00", "buy", "yes", 39, 0.62))  # 24.18 + 0.78 = 24.96
    assert ok.allowed
    over = verdict(make_request("KXFED-26DEC-T4.00", "buy", "yes", 40, 0.62), manual=True)  # 24.80 + 0.80
    assert not over.allowed and "$25.60" in over.reason and "per-trade" in over.reason


def test_market_state_checks():
    assert "isn't open" in verdict(m=market(status="closed"), manual=True).reason
    assert "Nobody is selling Yes" in verdict(m=market(yes_ask=None), manual=True).reason
    near = verdict(m=market(close_time=NOW + timedelta(minutes=9)), manual=True)
    assert not near.allowed and failed(near)["Not about to close"] == HARD
    assert verdict(m=market(close_time=NOW + timedelta(minutes=11))).allowed
    assert not check_order(make_request("KXA-1", "buy", "yes", 1, 0.5), None, S, state(), NOW, True).allowed


@pytest.mark.parametrize("m,name", [
    (market(yes_bid=0.95, yes_ask=0.97), "Price band"),
    (market(yes_bid=0.02, yes_ask=0.03), "Price band"),
    (market(volume_24h=100), "Liquidity"),
    (market(yes_bid=0.50, yes_ask=0.62), "Liquidity"),  # a 12-cent spread
])
def test_review_checks_stop_automatic_trades_but_not_approved_ones(m, name):
    price = m.yes_ask
    req = make_request("KXFED-26DEC-T4.00", "buy", "yes", 2, price)
    auto = verdict(req, m=m)
    assert not auto.allowed and failed(auto) == {name: REVIEW}
    assert verdict(req, m=m, manual=True).allowed


def test_cooldown_is_a_review_check():
    st = state(last_trade_at={"KXFED-26DEC-T4.00": NOW - timedelta(minutes=10)})
    assert failed(verdict(st=st)) == {"Cooldown": REVIEW} and verdict(st=st, manual=True).allowed
    st = state(last_trade_at={"KXFED-26DEC-T4.00": NOW - timedelta(minutes=31)})
    assert verdict(st=st).allowed


def test_the_price_band_is_configurable():
    s = PredictionSettings(enabled=True, min_price=0.02, max_price=0.98)
    m = market(yes_bid=0.95, yes_ask=0.96)
    assert verdict(make_request("KXFED-26DEC-T4.00", "buy", "yes", 2, 0.96), m=m, s=s).allowed


def test_sells_skip_buy_limits_but_not_the_rules():
    held = {"KXFED-26DEC-T4.00": {"outcome": "yes", "qty": 10}}
    sell = make_request("KXFED-26DEC-T4.00", "sell", "yes", 10, 0.55)
    # killed, halted, over every limit: selling what you hold still works
    v = verdict(sell, st=state(held=held, killed=True, halted=True, exposure=999, cash=0, open_markets=99))
    assert v.allowed
    assert "Nobody is buying Yes" in verdict(sell, m=market(yes_bid=None), st=state(held=held)).reason
    assert "nothing to sell" in verdict(sell).reason
    assert not verdict(sell, st=state(held=held, live=True)).allowed


# ---------------------------------------------------------------------------------------------- settings
def test_defaults_are_off_and_careful():
    s = AppSettings().predictions
    assert s.enabled is False and s.mode == "watch" and s.desk == "auto"
    assert (s.max_per_trade_usd, s.max_total_exposure_usd, s.max_open_positions) == (25.0, 200.0, 10)
    assert (s.min_price, s.max_price, s.min_volume_24h, s.max_spread) == (0.05, 0.95, 500, 0.05)
    assert (s.no_trade_minutes_before_close, s.min_edge_points) == (10, 8.0)
    assert s.categories == ["Economics", "Financials", "Politics", "Companies"]


def test_settings_validation():
    assert PredictionSettings(categories="Economics, economics ,Crypto,").categories == ["Economics", "Crypto"]
    with pytest.raises(ValidationError):
        PredictionSettings(min_price=0.5, max_price=0.5)
    with pytest.raises(ValidationError):
        PredictionSettings(mode="yolo")
    with pytest.raises(ValidationError):
        PredictionSettings(max_per_trade_usd=0)


def test_config_migration_adds_predictions_switched_off(tmp_path):
    path = tmp_path / "config.json"
    data = AppSettings().model_dump(mode="json")
    data["schema_version"] = 7
    data["predictions"] = {"enabled": True, "mode": "auto"}  # whatever an older file says
    path.write_text(json.dumps(data), encoding="utf-8")
    store = ConfigStore(path)
    assert store.settings.predictions.enabled is False and store.settings.predictions.mode == "watch"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["schema_version"] == 8 and saved["predictions"]["enabled"] is False
    # from now on the user's choice is kept
    store.update({"predictions": {"enabled": True}})
    assert ConfigStore(path).settings.predictions.enabled is True
