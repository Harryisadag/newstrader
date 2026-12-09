"""Which open markets a news story may move - cheap and fast, no AI.

Two signals, added up:
- a hand-made map from big economic topics to Kalshi series (Fed / rate cut -> the fed funds series, CPI / inflation
  -> the CPI series, jobs, GDP, gas prices, tariffs, the White House...)
- word overlap between the story and each market's question and rules, weighted TF-IDF style (a word that appears
  in few markets counts more; names in the headline count double)

Each story gets its top 5 markets, at most 2 from the same event (the strikes nearest 50/50, the ones news moves most).
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

from .models import Market

MIN_SCORE = 0.12
TOPIC_SERIES_BOOST = 0.3
TOPIC_CATEGORY_BOOST = 0.04
MAX_PER_EVENT = 2
TOP_N = 5
STOP = frozenset("""
a about above after again against all also am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers him
his how i if in into is it its itself just me more most my no nor not now of off on once only or other our out over
own same she should so some such than that the their them then there these they this those through to too under
until up very was we were what when where which while who whom why will with would you your yes market markets
resolve resolves resolved resolution following published official website according per said says say new news
reported report reports week weeks month months year years today day days time ahead first last next
""".split())
CALENDAR = frozenset("""january february march april may june july august september october november december monday
tuesday wednesday thursday friday saturday sunday""".split())
_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NAME = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-zA-Z]{2,})\b")


@dataclass(frozen=True)
class Topic:
    key: str
    label: str
    pattern: re.Pattern
    series: tuple[str, ...] = ()  # series ticker prefixes
    categories: tuple[str, ...] = ()


def _t(key, label, pattern, series=(), categories=()) -> Topic:
    return Topic(key, label, re.compile(pattern, re.IGNORECASE), tuple(series), tuple(categories))


TOPICS = (
    _t("fed", "Fed and interest rates",
       r"\b(fed|fomc|federal reserve|powell|rate cuts?|rate hikes?|cuts? rates|hikes? rates|interest rates?|"
       r"basis points?|bps|fed funds|monetary policy|central bank)\b",
       ("KXFED", "KXRATECUT", "KXFOMC")),
    _t("inflation", "Inflation (CPI)", r"\b(cpi|inflation|consumer prices?|pce|core prices|price index)\b",
       ("KXCPI", "KXPCE", "KXECONSTATCORECPI")),
    _t("jobs", "Jobs and unemployment",
       r"\b(payrolls?|jobs report|nonfarm|non-farm|unemployment|jobless|labor market|hiring|layoffs?)\b",
       ("KXPAYROLL", "KXU3", "KXJOBLESS", "KXUNEMP")),
    _t("gdp", "Economic growth (GDP)", r"\b(gdp|gross domestic product|economic growth|recession|economy (grew|shrank))\b",
       ("KXGDP", "KXRECSS")),
    _t("gas", "Gas and oil prices", r"\b(gas prices?|gasoline|pump prices?|oil prices?|crude|opec|brent|wti)\b",
       ("KXAAAGAS", "KXGAS", "KXWTI", "KXOIL", "KXBRENT")),
    _t("tariffs", "Tariffs and trade", r"\b(tariffs?|trade war|trade deal|import tax(es)?|duties)\b", ("KXTARIFF",)),
    _t("politics", "The White House and Congress",
       r"\b(trump|white house|president|congress|senate|house speaker|supreme court|shutdown|executive order|"
       r"vance|elections?|governor)\b",
       ("KXTRUMP", "KXWH", "KXGOVSHUT", "KXSCOTUS", "KXSENATE", "KXHOUSE"), ("Politics", "Elections")),
    _t("stocks", "The stock market", r"(s&p 500|\bs&p\b|\bnasdaq\b|\bdow jones\b|\bstock market\b|\bwall street\b)",
       ("KXINX", "KXNASDAQ", "KXDOW")),
    _t("crypto", "Crypto", r"\b(bitcoin|btc|ether|ethereum|crypto(currency)?)\b", ("KXBTC", "KXETH"), ("Crypto",)),
)


def stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokens(text: str) -> list[str]:
    return [stem(w) for w in _WORD.findall(str(text or "").lower()) if w not in STOP and len(w) > 1]


def names(text: str) -> set[str]:
    """Capitalised words that aren't the first word of a sentence ("Powell", "Nvidia", "Trump")."""
    return {stem(n.lower()) for n in _NAME.findall(str(text or "")) if n.lower() not in STOP | CALENDAR}


def topics_for(text: str) -> list[Topic]:
    return [t for t in TOPICS if t.pattern.search(text or "")]


@dataclass
class Match:
    ticker: str
    event_ticker: str
    score: float
    why: str
    topics: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"ticker": self.ticker, "event_ticker": self.event_ticker, "score": round(self.score, 3),
                "why": self.why, "topics": self.topics}


class Matcher:
    """A word index over the open markets. Rebuild it when the market index changes (cheap: a few thousand markets)."""

    def __init__(self):
        self.version = -1
        self.markets: dict[str, Market] = {}
        self.postings: dict[str, dict[str, float]] = {}
        self.idf: dict[str, float] = {}
        self.norm: dict[str, float] = {}

    def rebuild(self, markets: Iterable[Market], version: int = 0) -> None:
        self.markets = {m.ticker: m for m in markets}
        postings: dict[str, dict[str, float]] = defaultdict(dict)
        for m in self.markets.values():
            weights: dict[str, float] = defaultdict(float)
            for text, w in ((m.title, 1.0), (m.yes_sub_title, 1.0), (m.event_title, 0.8), (m.subtitle, 0.5),
                            (m.rules_primary, 0.25)):
                for tok in tokens(text):
                    weights[tok] = max(weights[tok], w)
            for tok, w in weights.items():
                postings[tok][m.ticker] = w
        n = max(1, len(self.markets))
        self.postings = dict(postings)
        self.idf = {tok: math.log(1 + n / len(docs)) for tok, docs in self.postings.items()}
        norm: dict[str, float] = defaultdict(float)
        for tok, docs in self.postings.items():
            for ticker, w in docs.items():
                norm[ticker] += (w * self.idf[tok]) ** 2
        self.norm = {t: math.sqrt(v) or 1.0 for t, v in norm.items()}
        self.version = version

    def match(self, title: str, body: str = "", limit: int = TOP_N, per_event: int = MAX_PER_EVENT,
              min_score: float = MIN_SCORE) -> list[Match]:
        text = f"{title}\n{body[:600]}"
        found = topics_for(text)
        weights: dict[str, float] = defaultdict(float)
        for tok in tokens(title):
            weights[tok] = max(weights[tok], 1.0)
        for tok in tokens(body[:600]):
            weights[tok] = max(weights[tok], 0.5)
        named = names(title)
        for tok in named:
            if tok in weights:
                weights[tok] *= 2.0
        rare = math.log(1 + max(1, len(self.markets)))  # a word no market uses counts as the rarest
        qnorm = math.sqrt(sum((w * self.idf.get(t, rare)) ** 2 for t, w in weights.items())) or 1.0
        scores: dict[str, float] = defaultdict(float)
        shared: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for tok, w in weights.items():
            idf = self.idf.get(tok)
            if not idf:
                continue
            for ticker, mw in self.postings[tok].items():
                part = w * mw * idf * idf / (qnorm * self.norm[ticker])
                scores[ticker] += part
                shared[ticker].append((part, tok))
        boosted: dict[str, list[str]] = defaultdict(list)
        for t in found:
            for ticker, m in self.markets.items():
                if t.series and any(m.series_ticker.startswith(p) or ticker.startswith(p) for p in t.series):
                    scores[ticker] += TOPIC_SERIES_BOOST
                    boosted[ticker].append(t.label)
                elif t.categories and m.category in t.categories and ticker in scores:
                    scores[ticker] += TOPIC_CATEGORY_BOOST
        for ticker in list(scores):
            words = {w for _p, w in shared[ticker]}
            if not boosted[ticker] and len(words) < 2 and not words & named:
                del scores[ticker]  # one shared common word isn't enough
        ranked = sorted((s, t) for t, s in scores.items() if s >= min_score and t in self.markets)
        ranked.sort(key=lambda x: (-round(x[0], 3), abs((self.markets[x[1]].implied_probability or 0.5) - 0.5),
                                   -self.markets[x[1]].volume_24h))
        out: list[Match] = []
        per: dict[str, int] = defaultdict(int)
        for score, ticker in ranked:
            m = self.markets[ticker]
            if per[m.event_ticker] >= per_event:
                continue
            per[m.event_ticker] += 1
            words = [w for _p, w in sorted(shared[ticker], reverse=True)[:4]]
            parts = []
            if boosted[ticker]:
                parts.append("topic: " + ", ".join(dict.fromkeys(boosted[ticker])))
            if words:
                parts.append("shared words: " + ", ".join(words))
            out.append(Match(ticker, m.event_ticker, score, "; ".join(parts), list(dict.fromkeys(boosted[ticker]))))
            if len(out) >= limit:
                break
        return out
