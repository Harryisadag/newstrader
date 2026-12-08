"""Prediction markets: PAPER ONLY.

Yes/No event contracts listed on Kalshi ("Will the Fed cut rates in December?"). Each contract costs $0.01-$0.99 and
pays $1.00 if its side wins, $0 if not. NewsTrader only ever paper-trades them:

- through Alpaca's paper account (event-contract orders only ever go to paper-api.alpaca.markets, never live), or
- through the built-in prediction paper desk when there's no Alpaca account (fills like Alpaca's paper rules, from
  Kalshi's free public quotes, and settles from Kalshi's results).

Polymarket is read-only reference data: no wallet, no keys, no signing, nothing is ever sent to it.

- models.py      dataclasses and parsers (pure functions)
- http.py        one host's JSON requests: the rate limit, retries on 429 / 5xx
- kalshi.py      Kalshi's free public market data (prices, order books, results)
- alpaca.py      Alpaca's event-contract discovery, and the paper-only order client
- polymarket.py  Polymarket's public market list (read-only)
- index.py       the market index (memory + SQLite)
- orders.py      order rules, fees and the ticket maths
- sim.py         the built-in prediction paper desk
- risk.py        the risk checks
- matching.py    which open markets a news story may move
- ai.py          Pro AI's probability for a market, and the edge after fees
- scoreboard.py  is the AI better than the crowd? (Brier scores, calibration)
- service.py     the background service that ties it together
"""
