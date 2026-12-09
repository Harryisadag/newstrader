"""Prediction markets: news matching, Pro AI's question and answer, the edge after fees, and the scoreboard (Brier
scores, calibration, the auto-trading unlock) on synthetic resolutions."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from newstrader.predictions import ai as AI
from newstrader.predictions import scoreboard as SB
from newstrader.predictions.matching import Matcher, names, tokens, topics_for
from newstrader.predictions.models import Market

NOW = datetime(2026, 12, 8, 17, 0, tzinfo=UTC)


def mk(ticker, title, event=None, series=None, category="Economics", yes=0.5, rules="", sub="", vol=1000.0) -> Market:
    event = event or ticker.rsplit("-", 1)[0]
    return Market(ticker=ticker, event_ticker=event, series_ticker=series or event.split("-")[0], title=title,
                  yes_sub_title=sub, rules_primary=rules, category=category, status="active", yes_bid=yes - 0.01,
                  yes_ask=yes + 0.01, no_bid=round(0.99 - yes, 2), no_ask=round(1.01 - yes, 2), volume_24h=vol,
                  close_time=NOW + timedelta(days=5))


MARKETS = [
    *[mk(f"KXFED-26DEC-T{r:.2f}", f"Will the upper bound of the federal funds rate be above {r:.2f}% following the "
         f"Fed's Dec 9, 2026 meeting?", yes=y,
         rules="If the upper bound of the target federal funds rate published by the Federal Reserve is greater ...")
      for r, y in ((3.25, 0.97), (3.50, 0.80), (3.75, 0.45), (4.00, 0.10))],
    mk("KXCPI-26DEC-T0.3", "Will CPI rise more than 0.3% in December 2026?", rules="Bureau of Labor Statistics CPI"),
    mk("KXPAYROLLS-26DEC-T50000", "Will nonfarm payrolls be above 50,000 in December?"),
    mk("KXTRUMPSAY-26DEC-TARIFF", "Will Trump say 'tariff' at his next press conference?", category="Politics",
       series="KXTRUMPSAY"),
    mk("KXNVDAEARN-27FEB-BEAT", "Will Nvidia beat revenue estimates in its February 2027 earnings report?",
       category="Companies", series="KXNVDAEARN"),
    mk("KXNBA-26DEC08-BOS", "Will Boston win against Atlanta?", category="Sports", series="KXNBA"),
]


@pytest.fixture(scope="module")
def matcher():
    m = Matcher()
    m.rebuild(MARKETS, version=1)
    return m


def test_tokens_and_names():
    assert tokens("The Fed cuts rates; payrolls jumped!") == ["fed", "cut", "rate", "payroll", "jumped"]
    assert names("Fed chair Powell says Nvidia and Trump matter. Then") == {"powell", "nvidia", "trump"}
    assert [t.key for t in topics_for("Powell signals a rate cut as inflation cools")] == ["fed", "inflation"]
    assert topics_for("Lakers beat the Celtics") == []


def test_fed_news_finds_the_fed_markets_nearest_fifty_fifty(matcher):
    found = matcher.match("Fed's Powell signals a December rate cut is likely")
    assert found, "no match"
    fed = [f for f in found if f.ticker.startswith("KXFED")]
    assert len(fed) == 2  # at most 2 per event...
    assert {f.ticker for f in fed} == {"KXFED-26DEC-T3.75", "KXFED-26DEC-T3.50"}  # ...the least certain ones
    assert "Fed and interest rates" in fed[0].why and fed[0].topics == ["Fed and interest rates"]
    assert all(not f.ticker.startswith("KXNBA") for f in found)


def test_other_topics(matcher):
    assert matcher.match("CPI report: consumer prices rose 0.4% in November")[0].ticker == "KXCPI-26DEC-T0.3"
    assert matcher.match("Jobs report: nonfarm payrolls beat forecasts")[0].ticker == "KXPAYROLLS-26DEC-T50000"
    trump = matcher.match("Trump threatens new tariffs on European cars")
    assert trump[0].ticker == "KXTRUMPSAY-26DEC-TARIFF"
    nvda = matcher.match("Nvidia shares rise ahead of earnings")
    assert nvda[0].ticker == "KXNVDAEARN-27FEB-BEAT" and "nvidia" in nvda[0].why


def test_unrelated_news_matches_nothing(matcher):
    assert matcher.match("Local bakery wins award for best croissant") == []
    assert len(matcher.match("Fed CPI payrolls Trump tariffs Nvidia", limit=5)) <= 5


def test_an_empty_index_is_harmless():
    assert Matcher().match("Fed cuts rates") == []


# ---------------------------------------------------------------------------------------------- Pro AI's question
def test_the_question_has_the_rules_price_and_news():
    m = MARKETS[2]
    text = AI.user_message(m, "Powell hints at a cut", "Powell said the committee could cut rates.", "Reuters", NOW)
    assert "Market question: Will the upper bound" in text and "Rules: If the upper bound" in text
    assert "The crowd's current price: $0.46 for Yes (about 46%)" in text
    assert "News (Reuters): Powell hints at a cut" in text and "could cut rates" in text
    assert text.endswith("what is the probability that this market resolves YES?")
    assert "Tue Dec 08, 2026 12:00 PM ET" in text


def test_the_schema_puts_the_cases_first():
    s = AI.schema()
    assert list(s["properties"]) == ["bull_case", "bear_case", "reasoning", "probability", "confidence"]
    assert s["properties"]["probability"] == {"type": "number", "minimum": 0, "maximum": 1}
    assert s["additionalProperties"] is False and set(s["required"]) == set(s["properties"])


GOOD = {"bull_case": "Cooling inflation.", "bear_case": "Sticky wages.", "reasoning": "A cut looks likely.",
        "probability": 0.72, "confidence": 70}


def test_parse_answer():
    assert AI.parse_answer(json.dumps(GOOD)) == GOOD
    assert AI.parse_answer("```json\n" + json.dumps(GOOD) + "\n```")["probability"] == 0.72
    assert AI.parse_answer(json.dumps({**GOOD, "probability": 1}))["probability"] == 1.0


@pytest.mark.parametrize("bad", [
    "not json", "[]", {**GOOD, "probability": 72}, {**GOOD, "probability": -0.1}, {**GOOD, "probability": "0.7"},
    {**GOOD, "probability": True}, {**GOOD, "confidence": 70.5}, {**GOOD, "confidence": 101},
    {k: v for k, v in GOOD.items() if k != "bear_case"}, {**GOOD, "reasoning": "   "},
])
def test_bad_answers_are_refused(bad):
    with pytest.raises(AI.BadAnswer):
        AI.parse_answer(bad if isinstance(bad, str) else json.dumps(bad))


def test_edge_after_fees():
    m = Market(ticker="KXA-1", yes_bid=0.56, yes_ask=0.58, no_bid=0.42, no_ask=0.44, status="active")
    e = AI.edge(0.72, m)
    assert e == {"side": "yes", "edge_points": 12.0, "price": 0.58, "yes_edge": 12.0, "no_edge": -18.0}
    e = AI.edge(0.30, m)
    assert e["side"] == "no" and e["edge_points"] == 24.0 and e["price"] == 0.44  # 0.70 - 0.44 - 0.02
    assert AI.edge(0.5, Market(ticker="KXA-1"))["side"] is None
    assert AI.headline(0.72, 0.57) == "AI thinks 72%, market says 57%"


# ---------------------------------------------------------------------------------------------- the scoreboard
def row(ai, market, outcome, side="yes", category="Economics", status="resolved", yes_ask=None, no_ask=None):
    return {"ai_prob": ai, "market_prob": market, "outcome_value": outcome, "side": side, "category": category,
            "status": status, "yes_ask": yes_ask if yes_ask is not None else market + 0.01,
            "no_ask": no_ask if no_ask is not None else round(1.01 - market, 2)}


def test_brier_scores_and_hit_rate():
    assert SB.brier(0.7, 1) == pytest.approx(0.09) and SB.brier(0.5, 0) == 0.25
    rows = [row(0.8, 0.6, 1), row(0.3, 0.4, 0, side="no"), row(0.7, 0.6, 0), row(0.5, 0.5, 1, status="open")]
    s = SB.summarize(rows)
    assert s["resolved"] == 3 and s["open"] == 1
    assert s["brier_ai"] == pytest.approx((0.04 + 0.09 + 0.49) / 3, abs=1e-4)
    assert s["brier_market"] == pytest.approx((0.16 + 0.16 + 0.36) / 3, abs=1e-4)
    assert s["ai_better"] is True and s["hits"] == 2 and s["hit_rate"] == pytest.approx(2 / 3, abs=1e-4)
    # 1 contract each: yes at 0.61 won 1 (+0.37), no at 0.61 won (+0.37), yes at 0.61 lost (-0.63)
    assert s["pnl_per_contract"] == pytest.approx(0.37 + 0.37 - 0.63, abs=1e-6)


def test_calibration_buckets():
    rows = [row(0.72, 0.6, 1), row(0.75, 0.6, 0), row(0.05, 0.1, 0)]
    cal = {b["bucket"]: b for b in SB.summarize(rows)["calibration_ai"]}
    assert cal["70-80%"]["count"] == 2 and cal["70-80%"]["actual"] == 0.5 and cal["70-80%"]["avg_forecast"] == 0.735
    assert cal["0-10%"]["count"] == 1 and cal["50-60%"]["count"] == 0 and len(cal) == 10
    assert SB.summarize([row(1.0, 0.9, 1)])["calibration_ai"][-1]["count"] == 1  # 100% goes in the top bucket


def test_by_category_and_scalar_outcomes():
    rows = [row(0.8, 0.6, 1), row(0.2, 0.3, 0, side="no", category="Politics"), row(0.6, 0.5, 0.37)]
    cats = {c["category"]: c for c in SB.summarize(rows)["by_category"]}
    assert cats["Economics"]["resolved"] == 2 and cats["Politics"]["resolved"] == 1
    assert SB.side_won("yes", 0.37) is False and SB.side_won("no", 0.37) is True and SB.side_won(None, 1) is None


def test_auto_trading_unlock():
    few = SB.summarize([row(0.9, 0.6, 1)] * 29)
    ok, why = SB.auto_unlocked(few)
    assert not ok and "29 so far" in why
    worse = SB.summarize([row(0.9, 0.6, 0)] * 15 + [row(0.6, 0.6, 1)] * 15)
    ok, why = SB.auto_unlocked(worse)
    assert not ok and "isn't better" in why
    better = SB.summarize([row(0.9, 0.6, 1)] * 20 + [row(0.2, 0.4, 0, side="no")] * 10)
    ok, why = SB.auto_unlocked(better)
    assert ok and better["resolved"] == 30 and "Unlocked" in why
    assert SB.summarize([])["resolved"] == 0 and SB.summarize([])["brier_ai"] is None


def test_realized_by_category():
    rows = [{"category": "Economics", "pnl": 3.3}, {"category": "Economics", "pnl": -6.7}, {"category": None, "pnl": 1}]
    out = {r["category"]: r for r in SB.realized_by_category(rows)}
    assert out["Economics"] == {"category": "Economics", "pnl": -3.4, "count": 2, "won": 1}
    assert out["Other"]["count"] == 1
