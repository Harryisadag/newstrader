"""Reads Alpaca's prediction-market (Kalshi event contract) documentation and probes the API paths, so the app can
be built against the real thing. Run by .github/workflows/check-prediction-markets.yml (on demand).

    python scripts/check_prediction_markets.py

Prints page text (scripts, styles and navigation stripped) and, without keys, which API paths exist (401/403 means
the path exists and needs keys; 404 means it doesn't). With ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY set (paper
keys), it also lists a few real series, events and contracts - read-only, it never places an order.
"""

from __future__ import annotations

import os
import re
import sys
from html import unescape
from urllib.parse import urljoin, urlparse

import httpx

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/129.0 Safari/537.36")
START = [
    "https://alpaca.markets/blog/alpaca-launches-prediction-markets-for-paper-trading-on-trading-api/",
    "https://docs.alpaca.markets/docs/prediction-markets",
    "https://docs.alpaca.markets/docs/event-contracts",
    "https://docs.alpaca.markets/docs/prediction-markets-trading",
]
WORDS = re.compile(r"predict|event[-_ ]?contract|kalshi", re.I)
MAX_PAGES = 30


def text_of(html: str) -> str:
    html = re.sub(r"(?is)<(script|style|noscript|svg|nav|footer|header)\b.*?</\1>", " ", html)
    html = re.sub(r"(?i)<br\s*/?>|</(p|div|li|h[1-6]|tr|pre|code|table)>", "\n", html)
    text = unescape(re.sub(r"<[^>]+>", " ", html))
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def links_of(html: str, base: str) -> list[str]:
    out = []
    for href in re.findall(r'href="([^"#]+)', html):
        url = urljoin(base, unescape(href))
        host = urlparse(url).netloc
        if host.endswith("alpaca.markets") and WORDS.search(url) and url not in out:
            out.append(url)
    return out


def sitemap_urls(c: httpx.Client) -> list[str]:
    found = []
    for sm in ("https://docs.alpaca.markets/sitemap.xml", "https://alpaca.markets/sitemap.xml"):
        try:
            body = c.get(sm).text
        except Exception:
            continue
        for loc in re.findall(r"<loc>([^<]+)</loc>", body):
            if loc.endswith(".xml"):
                try:
                    sub = c.get(loc).text
                    found += [u for u in re.findall(r"<loc>([^<]+)</loc>", sub) if WORDS.search(u)]
                except Exception:
                    pass
            elif WORDS.search(loc):
                found.append(loc)
    return list(dict.fromkeys(found))


def main() -> int:
    out: list[str] = ["## Alpaca prediction markets - docs and API", ""]
    with httpx.Client(headers={"User-Agent": UA}, timeout=25, follow_redirects=True) as c:
        # the docs publish an index for AI tools (llms.txt); every page also has a .md version
        index_pages = []
        for idx in ("https://docs.alpaca.markets/us/llms.txt", "https://docs.alpaca.markets/llms.txt"):
            try:
                body = c.get(idx).text
            except Exception as exc:
                out += [f"### {idx}", "", f"error: {exc}", ""]
                continue
            hits = [ln for ln in body.splitlines() if re.search(r"event|predict|contract|kalshi", ln, re.I)]
            out += [f"### {idx}", "", f"{len(body.splitlines())} lines; matching:", "```", *hits[:80], "```", ""]
            for ln in hits:
                for u in re.findall(r"\((https://docs\.alpaca\.markets/[^)\s]+)\)", ln):
                    index_pages.append(u if u.endswith(".md") else u + ".md")
        queue = list(dict.fromkeys(index_pages[:22] + START + sitemap_urls(c)))
        out += ["### pages found", "", *[f"- {u}" for u in queue], ""]
        seen: set[str] = set()
        while queue and len(seen) < MAX_PAGES:
            url = queue.pop(0)
            if url in seen:
                continue
            seen.add(url)
            try:
                r = c.get(url)
            except Exception as exc:
                out += [f"### {url}", "", f"error: {exc}", ""]
                continue
            out += [f"### {url}", "", f"HTTP {r.status_code}", ""]
            if r.status_code != 200:
                continue
            html = r.text
            # readme.io docs embed their content as JSON; also keep any OpenAPI spec links
            specs = re.findall(r'https://[^"\']+openapi[^"\']*\.json', html)
            if specs:
                out.append("openapi links: " + ", ".join(dict.fromkeys(specs)))
            if url.endswith(".md"):
                out += ["```", html[:14000], "```", ""]
                continue
            body = text_of(html)
            start = max(0, body.lower().find("predict") - 400)
            out += ["```", body[start:start + 12000], "```", ""]
            queue += [u for u in links_of(html, url) if u not in seen]
        # probe API paths (no keys: 401/403 = exists, 404 = not there)
        key, secret = os.environ.get("ALPACA_API_KEY_ID", ""), os.environ.get("ALPACA_API_SECRET_KEY", "")
        headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret} if key and secret else {}
        probes = [
            "https://data.alpaca.markets/v1beta1/predictions/series",
            "https://data.alpaca.markets/v1beta1/predictions/events",
            "https://data.alpaca.markets/v1beta1/predictions/contracts",
            "https://data.alpaca.markets/v1beta1/predictions/markets",
            "https://data.alpaca.markets/v1beta1/prediction-markets/series",
            "https://data.alpaca.markets/v1beta1/prediction-markets/events",
            "https://data.alpaca.markets/v1beta1/event-contracts/series",
            "https://data.alpaca.markets/v1beta1/events",
            "https://data.alpaca.markets/v1beta1/series",
            "https://data.alpaca.markets/v2/predictions/series",
            "https://paper-api.alpaca.markets/v2/assets?asset_class=event_contract",
            "https://paper-api.alpaca.markets/v2/assets?asset_class=prediction",
        ]
        out += ["### API path probes", "", f"keys used: {bool(headers)}", "", "| URL | HTTP | body |", "|---|---|---|"]
        for url in probes:
            try:
                r = c.get(url, headers=headers)
                body = r.text[:160].replace("|", "/").replace("\n", " ")
                out.append(f"| {url} | {r.status_code} | {body} |")
            except Exception as exc:
                out.append(f"| {url} | error | {exc} |")
        out += public_market_data(c)
    print("\n".join(out))
    return 0


def public_market_data(c: httpx.Client) -> list[str]:
    """Kalshi's own public market data (no account needed; Alpaca's paper fills use Kalshi's live quotes) and
    Polymarket's public market list, for comparison."""
    k = "https://api.elections.kalshi.com/trade-api/v2"
    probes = [
        ("kalshi_series_fed", f"{k}/series/KXFED", {}),
        ("kalshi_events_fed", f"{k}/events", {"series_ticker": "KXFED", "status": "open", "with_nested_markets": "true",
                                              "limit": 3}),
        ("kalshi_markets_open", f"{k}/markets", {"status": "open", "limit": 5}),
        ("kalshi_market_fed", f"{k}/markets/KXFED-26DEC-T4.00", {}),
        ("kalshi_orderbook_fed", f"{k}/markets/KXFED-26DEC-T4.00/orderbook", {"depth": 5}),
        ("kalshi_series_list", f"{k}/series", {"category": "Economics"}),
        ("kalshi_events_cpi", f"{k}/events", {"series_ticker": "KXCPI", "status": "open", "limit": 3}),
        ("kalshi_trades", f"{k}/markets/trades", {"ticker": "KXFED-26DEC-T4.00", "limit": 5}),
        ("kalshi_exchange_status", f"{k}/exchange/status", {}),
        ("kalshi_market_settled", f"{k}/markets", {"status": "settled", "limit": 3}),
        ("polymarket_gamma_markets", "https://gamma-api.polymarket.com/markets",
         {"active": "true", "closed": "false", "limit": 3, "order": "volume24hr", "ascending": "false"}),
        ("polymarket_gamma_events", "https://gamma-api.polymarket.com/events",
         {"active": "true", "closed": "false", "limit": 2, "tag_slug": "fed"}),
    ]
    out = ["## Public prediction-market data", "", "| Check | HTTP | Size |", "|---|---|---|"]
    details: list[str] = []
    for name, url, params in probes:
        try:
            r = c.get(url, params=params)
            status, body = r.status_code, r.text
        except Exception as exc:
            status, body = f"error: {type(exc).__name__}", str(exc)
        out.append(f"| {name} | {status} | {len(body):,} |")
        details += [f"### {name}", "", f"`{url}` {params}", "", "```", body[:5000], "```", ""]
    return out + [""] + details


if __name__ == "__main__":
    sys.exit(main())
