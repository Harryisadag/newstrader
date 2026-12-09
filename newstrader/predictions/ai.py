"""Pro AI's probability for a market after a news story, and the edge after fees (pure functions + one ask).

The question: "Given this news, what's the probability this market resolves YES?" The answer is held to a strict
JSON schema (thinking off): {bull_case, bear_case, reasoning, probability 0-1, confidence 0-100}. The market's price
is shown to Pro AI as a reference (it knows nothing else about the question's base rate), and it's told to give its
own number - the scoreboard checks whether that number beats the crowd's.

The edge: buying a side at its ask and holding to the end wins $1 with the AI's probability, and costs the ask plus
the $0.02 fee. Edge in points = 100 x (probability - ask - fee), for whichever side is better.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from zoneinfo import ZoneInfo

from .models import Market
from .orders import FEE

NEW_YORK = ZoneInfo("America/New_York")
TEXT_MAX = {"bull_case": 300, "bear_case": 300, "reasoning": 400}
MAX_TOKENS = 600
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

SYSTEM = (
    "You are a careful forecaster for prediction markets. You get one Yes/No market question with its exact rules, "
    "the crowd's current price, and one news story. Estimate the probability that the market resolves YES under its "
    "rules, taking the news into account. The crowd's price is only a reference: give your own honest estimate. "
    "Most single news stories change little; move far from the crowd's price only when the story clearly settles "
    "the question or is big, fresh and directly about it. Write the bull case (for YES) and the bear case (for NO) "
    "first, then a short reasoning, then the probability (0 to 1) and how confident you are (0-100). Answer only with "
    "the JSON object."
)


def schema() -> dict:
    """Property order is kept: the cases come before the number."""
    props = {name: {"type": "string", "maxLength": n} for name, n in TEXT_MAX.items()}
    props["reasoning"]["minLength"] = 1
    props["probability"] = {"type": "number", "minimum": 0, "maximum": 1}
    props["confidence"] = {"type": "integer", "minimum": 0, "maximum": 100}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _when(dt: datetime | None) -> str:
    if dt is None:
        return "not given"
    return dt.astimezone(NEW_YORK).strftime("%a %b %d, %Y %I:%M %p ET")


def user_message(m: Market, news_title: str, news_body: str, news_source: str, now: datetime) -> str:
    yes = m.yes_ask if m.yes_ask is not None else m.implied_probability
    crowd = f"${yes:.2f} for Yes (about {yes * 100:.0f}%)" if yes is not None else "no price right now"
    rules = (m.rules_primary + ("\n" + m.rules_secondary if m.rules_secondary else ""))[:1500]
    body = re.sub(r"\s+", " ", news_body or "").strip()[:1500]
    return "\n".join([
        f"Now: {_when(now)}",
        f"Market question: {m.question()}",
        f"Rules: {rules or 'not given'}",
        f"Trading closes: {_when(m.close_time)}. Expected result: {_when(m.expected_expiration_time)}.",
        f"The crowd's current price: {crowd}.",
        "",
        f"News ({news_source or 'unknown source'}): {news_title}",
        body if body and body != news_title else "",
        "",
        "Given this news, what is the probability that this market resolves YES?",
    ]).strip()


class BadAnswer(ValueError):
    """Pro AI's answer didn't fit the schema."""


def parse_answer(text: str) -> dict:
    """The answer as a dict, or BadAnswer with the reason."""
    try:
        data = json.loads(_FENCE.sub("", (text or "").strip()))
    except (ValueError, TypeError) as exc:
        raise BadAnswer("the answer wasn't JSON") from exc
    if not isinstance(data, dict):
        raise BadAnswer("the answer wasn't a JSON object")
    p = data.get("probability")
    if isinstance(p, bool) or not isinstance(p, int | float) or not math.isfinite(p) or not 0 <= p <= 1:
        raise BadAnswer("the probability must be a number from 0 to 1")
    c = data.get("confidence")
    if isinstance(c, bool) or not isinstance(c, int | float) or not 0 <= c <= 100 or int(c) != c:
        raise BadAnswer("the confidence must be a whole number from 0 to 100")
    out = {"probability": round(float(p), 4), "confidence": int(c)}
    for name, n in TEXT_MAX.items():
        v = data.get(name)
        if not isinstance(v, str):
            raise BadAnswer(f"{name} is missing")
        out[name] = v.strip()[:n]
    if not out["reasoning"]:
        raise BadAnswer("the reasoning is empty")
    return out


def edge(probability: float, m: Market) -> dict:
    """The better side to buy and its edge after fees, in points (None when neither side has an ask)."""
    p = float(probability)
    sides = {}
    if m.yes_ask is not None:
        sides["yes"] = round((p - m.yes_ask - FEE) * 100, 1)
    if m.no_ask is not None:
        sides["no"] = round(((1 - p) - m.no_ask - FEE) * 100, 1)
    if not sides:
        return {"side": None, "edge_points": None, "price": None, "yes_edge": None, "no_edge": None}
    side = max(sides, key=lambda k: sides[k])
    return {"side": side, "edge_points": sides[side], "price": m.ask(side), "yes_edge": sides.get("yes"),
            "no_edge": sides.get("no")}


def headline(ai_prob: float, market_prob: float | None) -> str:
    """"AI thinks 72%, market says 58%"."""
    crowd = f"market says {market_prob * 100:.0f}%" if market_prob is not None else "market has no price"
    return f"AI thinks {ai_prob * 100:.0f}%, {crowd}"
