### https://docs.alpaca.markets/us/docs/prediction-markets.md

HTTP 200

```
---
updatedAt: 2026-12-02T14:34:05.000Z
agentTools:
  siteIndex: https://docs.alpaca.markets/llms.txt
  projectIndex: https://docs.alpaca.markets/us/llms.txt
---

# Prediction Markets

Prediction Markets let you trade Yes/No contracts tied to real-world events (also known as event contracts). Each contract ties a specific outcome (Yes or No) to a market (“Will NYC high temperature reach 120 degrees?”) and is valued between $0.01 and $0.99. Before the event, the price of a contract reflects the market’s implied probability of that outcome. After the event has happened, each contract pays $1.00 if your outcome is correct and $0 if it is not. In exceptional cases, a fractional amount may be paid out.

Event contracts use the same Trading API endpoints as stocks, options, and crypto, with an additional `event_outcome` parameter to specify `yes` or `no` when placing orders.

# Supported order types

Alpaca currently only supports limit orders for event contracts. Market, stop, stop limit, and trailing stop orders are rejected with invalid order type for event contract trading.

Supported `time_in_force` values are `day`, `gtc`, `ioc`, `fok`, and `gtd`. For prediction markets, `day` expires at the end of the calendar day in Eastern Time, including weekends and holidays. `gtd` needs an `expires_at` parameter.

Every order must include `event_outcome`, set to `yes` or `no`. Use it together with `side` for `POST /v2/orders`:&#x20;

| Action   | `side` | `event_outcome` |
| -------- | ------ | --------------- |
| Buy Yes  | `buy`  | `yes`           |
| Buy No   | `buy`  | `no`            |
| Sell Yes | `sell` | `yes`           |
| Sell No  | `sell` | `no`            |

# Sample requests

## Buy yes

```curl
POST https://paper-api.alpaca.markets/v2/orders

{
  "symbol": "KXFED-26DEC-T4.00",
  "qty": "10",
  "side": "buy",
  "type": "limit",
  "limit_price": "0.65",
  "time_in_force": "day",
  "event_outcome": "yes"
}
```

## Sell yes

```curl
POST https://paper-api.alpaca.markets/v2/orders

{
  "symbol": "KXFED-26DEC-T4.00",
  "qty": "10",
  "side": "sell",
  "type": "limit",
  "limit_price": "0.65",
  "time_in_force": "day",
  "event_outcome": "yes"
}
```

Orders and positions come back with `asset_class` set to `event_contract` and `event_outcome` populated. You can cancel a pending event contract order, or liquidate an event contract position, the same way as any other order via Trading API or dashboard.

## List orders

```curl
GET https://paper-api.alpaca.markets/v2/orders
```

## Patch order

```curl
PATCH https://paper-api.alpaca.markets/v2/orders/41617d6b-566e-401b-b00f-8623f712eb2f

{
  "symbol": "KXSENMAJ-27-CSCH",
  "qty": "1",
  "side": "buy",
  "type": "limit",
  "limit_price": "0.03",
  "time_in_force": "day",
  "event_outcome": "no"
}

```

## Delete order

```curl
DELETE https://paper-api.alpaca.markets/v2/orders/b1f782ff-f4b6-4973-851a-64e0ee381912​
```

## Get positions

```curl
GET https://paper-api.alpaca.markets/v2/positions
```

# Market data

With Alpaca’s Market Data APIs, event contracts can be queried before you trade.

Only active and recently resolved markets and pricing are available. No historical data or pricing is currently available for both active and settled contracts.

Kalshi’s Markets are organized like this:

**Category:&#x20;**&#x41; high-level discovery grouping for related series, such as sports, crypto, or weather. Each series has a category. Example: ‘Weather’

**Tag:&#x20;**&#x41; narrow group within a category. A series has one or more tags. Example: ‘Temperature’

**Series:** A collection of related events. Example: “NYC daily high temperature”

**Event:&#x20;**&#x41;n event is a collection of markets. Example: “NYC high on Jan 1”

**Market:** A question, combined with an outcome (yes or no), forms a tradable contract. Example: “Will that high be ≥ 60°F?”

To find a market, work down from the series to market:

1. Find a series. List series and filter by category:
   ```curl
   GET https://data.alpaca.markets/v1/event_contracts/series?exchanges=kalshi&categories=Sports&tags=Football
   ```
2. Find the series' events. Pass the series symbol:
   ```curl
   GET https://data.alpaca.markets/v1/event_contracts/events?series_symbols=KXNFL4QSPREAD
   ```
3. Find the event's contracts. Pass the event symbol:
   ```curl
   GET https://data.alpaca.markets/v1/event_contracts/contracts?event_symbols=KXNFL4QSPREAD-26NOV30CARTB
   ```

Use the symbol of the contract you want when you submit your order.

Active markets look like this:

```json
{
  "can_close_early": true,
  "categories": [
      "Sports"
  ],
  "close_ts": "2026-12-03T01:15:00Z",
  "contract_type": "binary",
  "currency": "USD",
  "event_symbol": "KXNFL4QSPREAD-26NOV30CARTB",
  "exchange": "kalshi",
  "exchange_status": "active",
  "expected_resolution_ts": "2026-12-01T04:15:00Z",
  "open_ts": "2026-11-26T01:40:00Z",
  "result": "",
  "rules_primary": "If Carolina wins by more than 10.5 points in the 4th Quarter   (excluding overtime)  of the Carolina vs Tampa Bay Pro Football game originally scheduled for Nov 30, 2026, then the market resolves to Yes.",
  "rules_secondary": "Only points scored during the 4th Quarter (excluding overtime)  of play count towards this market.\n\nKalshi is not affiliated, associated, authorized, endorsed by, or in any way officially connected with the Governing League. All trademarks, logos, and brand names are the property of their respective owners.",
  "status": "active",
  "subtitle": "Carolina wins by over 10.5 points",
  "symbol": "KXNFL4QSPREAD-26NOV30CARTB-CAR11",
  "tags": [],
  "title": "Carolina wins by over 10.5 points",
  "updated_at": "2026-11-26T01:22:41.997406Z"
}

```

# Settlement

When a market resolves, each contract pays $1.00 if your outcome is correct and $0 if it is not. In rare cases, a fractional amount may be paid out. The position is closed and any payout is added to your cash balance. This is recorded as a non-trade activity, not as a fill. It appears in the Activities tab on the Trading API dashboard and is available through the account activities endpoint.

Example of a settlement with a payout:

<Image src="https://files.readme.io/b2fafc1d1f6ee4e6a30c5b9bc5b455323ce96fe353d7d46fb367c6575f3239a6-2.png" align="center" caption="Settlement with payout" />

Example of a settlement without a payout:

<Image src="https://files.readme.io/e5317cded583846b8c7247c305acc70b4075cb8141c105a0bbe2ac32b9c9bef3-1.png" align="center" caption="Settlement without payout" />

You can also trade a contract before the market closes, but only if someone is on the other side. A buy is rejected when there is no ask, and a sell is rejected when there is no bid. This applies in paper trading too.

In paper trading, fills are simulated. Settlements and payouts follow real Kalshi resolutions and can take up to 24 hours to show in your account.

# Notes on prediction markets

* All event contract positions are long positions.
* You can hold either Yes or No on a market, but not both at the same time.
* Orders to buy the opposite outcome of an existing position in the same market are rejected. You must liquidate your existing position before sending a new order for the opposite outcome.
* Orders to buy the opposite outcome of an existing open order in the same market are rejected. You must cancel your existing order before sending a new order for the opposite outcome.
* `qty` must be a whole number of contracts. Fractional and notional orders are not supported.
* Event contracts are not restricted to US equity hours or holidays.
* Event contracts must be bought with settled cash in your account. Margin is not supported.
* New orders can only be placed through the Trading API.
* In the Trading API dashboard you can view and cancel/close orders and positions.
* Closing a position submits a limit sell at $0.01 with `time_in_force` set to `ioc`. If you already have an open buy for that contract, the close is rejected, because the sell would trade against your own order.
* A paper buy fills at the lowest ask. A paper sell fills at the highest bid. The number of contracts available at that price is ignored.
```


### https://docs.alpaca.markets/us/docs/prediction-markets-faqs.md

HTTP 200

```
---
updatedAt: 2026-12-02T14:34:20.000Z
agentTools:
  siteIndex: https://docs.alpaca.markets/llms.txt
  projectIndex: https://docs.alpaca.markets/us/llms.txt
---

# Prediction Markets FAQs

# What are prediction markets / event contracts?

Prediction Markets let you trade event contracts, a CFTC-regulated derivative tied to real-world outcomes. Each contract pays $1.00 per contract if the held outcome wins at resolution; otherwise it expires worthless (or pays a fractional amount on a `scalar` resolution). Prices reflect implied probability (e.g., $0.50 = \~50%).

***

# How are prediction markets / event contracts regulated in the U.S.?

Prediction Event contracts are CFTC-regulated derivatives.

***

# How can you enable paper prediction markets / event contracts trading?

All accounts are automatically enabled to paper trade Prediction Markets / Event Contracts. New orders can only be placed through Trading API. Trading API dashboard support for placing new orders is coming soon.

***

# Do trades in paper accounts settle the same way as trades in live accounts for prediction markets / event contracts?

Paper accounts follow actual Kalshi market resolutions to determine when positions close and how payouts are calculated. However, trade executions (fills) and the clearing and settlement processes are simulated rather than processed through live markets.

***

# What fees apply to trading prediction markets / event contracts?

A fee of $0.02 per contract, per side (buy and sell), applies. This includes $0.01 for Kalshi and $0.01 for Alpaca\*.

*\*Additional fees may apply.*

***

# Is margin supported for prediction markets / event contracts trading?

Margin trading is not supported for Prediction Markets. Event contracts can only be purchased using available cash in your account.

***

# What does "settlement" mean for prediction markets / event contract trading?

Market settlement refers to the final resolution of a market outcome (`yes`, `no`, or `scalar`), which determines the payout for each contract. Unlike traditional securities, trades settle immediately and do not follow the standard T+1 settlement cycle.

***

# What are prediction market categories, subcategories/tags, series, events, and markets?

**Category:** A high-level discovery grouping for related series, such as sports, crypto, or weather. Each series has a category. Example: ‘Weather’

**Tag:** A narrow group within a category. A series has one or more tags. Example: ‘Temperature’

**Series:** A collection of related events. Example: “NYC daily high temperature”

**Event:** An event is a collection of markets. Example: “NYC high on Jan 1”

**Market:** A question, combined with an outcome (yes or no), forms a tradable contract. Example: “Will that high be ≥ 60°F?”

***

# How to read an event contract symbol?

Each symbol reads in three parts. Take `KXFED-26DEC-T4.00` for example. `KXFED` is the series (the Fed funds rate), `26DEC` is the event (the December 2026 meeting), and `T4.00` is the market (above 4.00%). One event can hold several markets, one for each rate level, which in this case could be `T3.75` or `T4.25`.

***

# What categories of prediction markets are available?

Prediction Markets cover a wide range of categories, including politics, economics, entertainment, sports, and more. Available markets depend on what Kalshi offers and Alpaca supports, subject to applicable local regulations.

***

# How does pricing work for prediction market trading?

Prediction market contracts typically trade between $0.01 and $0.99. The price is the market’s implied probability of that outcome (e.g., `yes` at $0.65 ≈ 65% chance). At resolution, the winning outcome pays $1.00 per contract; the losing side pays $0 (or a fractional amount on a `scalar` resolution).

***

# How do I open and close a prediction market position?

Open by buying `yes` or `no` on a market. You cannot hold `yes` and `no` on the same market at once.

Close in either of two ways:

* Sell to close before the event resolves: sell your `yes` or `no` on the open market (subject to liquidity); lock in P\&L early.
* Hold through settlement (resolution): keep the position until Kalshi resolves the market; winners get paid, losers expire worthless.

***

# How can I place, manage, or close prediction markets orders and positions?

New prediction markets orders can only be placed through Trading API. However, you can cancel orders or close existing positions through the Trading API dashboard.

When closing a position through the Trading API dashboard, a limit sell order is submitted at $0.01 with `time_in_force` set to `ioc`. If an open buy order already exists for the same contract, sell order will be rejected to prevent trading against your own order.

***

# What order types are supported for prediction markets / event contracts?

Alpaca currently supports **limit orders only** for prediction markets. Market, stop, stop-limit, and trailing stop orders are not supported and will be rejected with an "invalid order type" error.

Supported Time in Force (TIF) options include:

* `day` – Day
* `gtc` – Good Till Canceled
* `ioc` – Immediate or Cancel
* `fok` – Fill or Kill
* `gtd` – Good Till Date

***

# Can I hold both Yes and No positions for the same market?

No. All prediction market positions are long positions, and you can hold either `yes` or `no` contracts in a given market, but not both simultaneously. Orders to purchase the opposite outcome while holding an existing position in the same market will be rejected.

***

# Are there any order quantity or buying power restrictions for prediction markets / event contracts?

Yes. Prediction markets can only be bought with cash already in the account. Margin and shorting are not supported. Orders must be for a whole number of contracts. Fractional and dollar-amount (notional) orders are not supported.

***

# How are prediction markets / event contract orders filled in paper trading accounts?

Paper trading fills orders from the live quote:

* Buy orders: Fill at the lowest ask when your limit price is at or above that ask.
* Sell orders: Fill at the highest bid when your limit price is at or below that bid.

An order fills only when it can match another order. That match is the opposite side of the same outcome, or the same side of the opposite outcome. For example, a yes buy fills only when someone is selling a yes or buying a no. Otherwise the order stays open. The number of contracts shown at that price is ignored, so the whole order can fill even when the displayed size is smaller.

***

# What are the trading hours for prediction markets / event contracts?

Prediction market contracts are not bound to U.S. equity market hours nor holidays. While a market is active on Kalshi, it is generally available for trading on a near-continuous basis (subject to Kalshi maintenance windows and any market-specific open/close times). Trading stops when Kalshi closes the market ahead of resolution.

***

# What are common reasons a prediction markets / event contracts order does not fill or is rejected?

Common reasons why orders are rejected before they reach the market are:

1. The order is not a limit order.
2. `qty` is a fraction or uses a dollar amount.
3. `event_outcome` is missing or is not `yes` or `no`.
4. The account does not have enough cash. Prediction markets cannot be bought on margin.
5. The order sells an outcome the account does not hold.
6. The account already holds the other outcome on the same market, or has an open order for it. You cannot hold both `yes` and `no` positions for the same market.

***

# How are prediction markets / event contracts orders routed through Alpaca?

Paper orders stay inside Alpaca. The simulator fills them from the live Kalshi quote, and they are not sent to Kalshi.

Live orders are routed to Kalshi for matching on Kalshi’s central limit order book. Alpaca does not match these orders internally.

<br />

<br />

*Disclosures: Prediction markets paper trading is simulated and uses virtual funds only. No actual trades are executed, and no real profits or losses are realized. Simulated trading may not accurately reflect actual market conditions, and simulated performance is not necessarily indicative of future results.*

*Futures and cleared swaps trading is offered by Alpaca Derivatives LLC, a registered Futures Commission Merchant with the Commodity Futures Trading Commission (CFTC) and a Member of the National Futures Association (NFA).*
```


### http://alpaca.markets/blog/alpaca-launches-prediction-markets-for-paper-trading-on-trading-api.md

HTTP 200

```
> ## Content Index
> Fetch the complete content index at: https://alpaca.markets/blog/llms.txt
> Use this file to discover other available public pages before exploring further.

# Alpaca Launches Prediction Markets for Paper Trading on Trading API
- URL: https://alpaca.markets/blog/alpaca-launches-prediction-markets-for-paper-trading-on-trading-api/
- Published: 2026-12-02T15:00:00.000Z
- Updated: 2026-12-02T15:04:03.000Z
- Description: Alpaca now offers prediction markets for paper trading through its Trading API. Test real-world event contract strategies with simulated cash.
- Author: Chiranjeev Shah
- Tags: Alpaca News, product update, trading api

Prediction markets are now available in paper trading through [Alpaca's Trading API](https://alpaca.markets/trading-api?ref=alpaca.markets). You can build and test strategies with simulated cash on Yes/No event contracts tied to real-world outcomes listed on Kalshi, a CFTC-regulated exchange that accounts for 75% of prediction market trading volume.1 This integration takes full advantage of Alpaca’s developer-first philosophy with orders going through the same API infrastructure you already use for stocks, options, and crypto, with one new field.

## What are prediction markets?

Prediction markets have moved into the mainstream this year, becoming one of the fastest-growing asset classes, with total trading volume projected to pass $400 billion in 2026.2 Driven by surging retail participation and broader institutional interest, their rapid adoption highlights a fundamental shift in how traders engage with real-world events. Prediction markets feature event contracts centered on specific, real-world questions. 

For example: “Will the upper bound of the federal funds rate be above 4.00% after the Fed's December 9, 2026 meeting?” Each market has two sides, Yes and No, and you buy the side you want to hold. Other questions could be around sports, weather, entertainment, economics, politics, and more.\*

## What to know about event contracts before trading

**Price**: Contracts typically trade between $0.01 and $0.99.

**Payout**: At resolution, each contract on the winning side pays $1.00\. The other side expires worthless. In rare circumstances where the outcome cannot be definitively determined as Yes or No, Kalshi may assign a fractional settlement value between $0.00 and $1.00 (known as a Scalar settlement). This represents an extraordinary resolution scenario. 

**One side at a time**: Simultaneous holdings of both Yes and No positions within a single market are not supported. Placing an order for the opposing side of an active position will result in rejection. To purchase the alternative side, you must first close out your current position.

**Hours**: Markets aren't bound to US equity hours or holidays. While Kalshi lists a market as active, it is generally tradable near-continuously, subject to Kalshi maintenance windows and each market's own open and close times.

## How to trade event contracts on Alpaca's Trading API

If you send stock orders through Alpaca, you already have most of the code. Event contracts use the same keys, endpoints, and order shape. The only addition is the new field: event\_outcome. 

```None
POST https://paper-api.alpaca.markets/v2/orders
{
  "symbol": "KXFED-26DEC-T4.00",
  "qty": "10",
  "side": "buy",
  "type": "limit",
  "time_in_force": "gtc",
  "limit_price": "0.97",
  "event_outcome": "yes"
}
```

*Illustrative request. The price shown was a real Kalshi ask on Nov 14, 2026, 1:54 PM ET. Prices move constantly, and this is not a recommendation.* 

### How to read an event contract symbol

Each symbol reads in three parts. Take `KXFED-26DEC-T4.00` for example. `KXFED` is the series (the Fed funds rate), `26DEC` is the event (the December 2026 meeting), and `T4.00` is the market (above 4.00%). One event can hold several markets, one for each rate level, which in this case could be `T3.75` or `T4.25`. 

### How to find a prediction market

With [Alpaca's Market Data APIs](https://alpaca.markets/data?ref=alpaca.markets), you don't need to guess symbols. Kalshi organizes its markets into series and events, and series are grouped by category and tag.

- A series is a set of related events, such as "NYC daily high temperature."
- An event is a set of related markets, such as "NYC high temperature on Jan 1."
- Each market (contract) has its own symbol, and you use that symbol to place an order.

To find a market, work down from series to contract:

1\. Find a series. List series and filter by category or tag:

```None
GET https://data.alpaca.markets/v1/event_contracts/series?exchanges=kalshi&categories=Sports&tags=Tennis
```

2\. Find the series' events. Pass the series symbol:

```None
GET https://data.alpaca.markets/v1/event_contracts/events?series_symbols=KXNFL4QSPREAD
```

3\. Find the event's contracts. Pass the event symbol:

```None
GET https://data.alpaca.markets/v1/event_contracts/contracts?event_symbols=KXNFL4QSPREAD-26NOV30CARTB
```

Use the symbol of the contract you want when you submit your order.

### How to open and close a prediction markets position

- **Open**: Buy Yes or No on a market.
- **Sell to close**: Sell your contracts before the market for that event closes, subject to liquidity.
- **Hold through resolution: When Kalshi resolves the market,** winning contracts pay $1.00 each and losing contracts expire worthless.

To open a position, send a buy order. To take the No side, set `event_outcome` to no:

```None
POST https://paper-api.alpaca.markets/v2/orders
{
  "symbol": "KXFED-26DEC-T4.00",
  "qty": "10",
  "side": "buy",
  "type": "limit",
  "time_in_force": "gtc",
  "limit_price": "0.04",
  "event_outcome": "no"
}
```

Accessing event contract positions uses the identical positions endpoint as stocks, options, and cryptocurrency: retrieve them via

```None
GET https://paper-api.alpaca.markets/v2/positions
```

To sell to close, send a sell order with the same symbol and outcome you hold:

```None
POST https://paper-api.alpaca.markets/v2/orders
{
  "symbol": "KXFED-26DEC-T4.00",
  "qty": "10",
  "side": "sell",
  "type": "limit",
  "time_in_force": "gtc",
  "limit_price": "0.03",
  "event_outcome": "no"
}
```

To hold through resolution, you don't need to send an order. When Kalshi resolves the market, the position closes on its own, and the payout shows up in your account activities as an NTA entry.

*Illustrative requests. The prices are hypothetical, and this is not a recommendation.*

### How to explore market data for prediction markets

Kalshi market data streams through `event_contracts`, alongside your existing Alpaca market data.

Get the latest quote for a market:

```None
GET https://data.alpaca.markets/v1/event_contracts/latest/quotes?symbols=KXFED-26DEC-T4.00&exchange=kalshi
```

Pull trade history:

```None
GET https://data.alpaca.markets/v1/event_contracts/trades?symbols=KXFED-26DEC-T4.00&exchange=kalshi&start=2026-11-14T00:00:00Z
```

## Paper trading with real outcomes

Paper trading uses simulated cash and simulated fills while position close-out and payouts follow real Kalshi market resolutions. That means you can test a strategy against a market that resolves on a real event and see exactly how your code handles settlement.

Live trading will follow, with the same markets available, subject to local regulations. 

## Built for developers running multi-asset strategies

Prediction market positions sit in the same account as your stocks, options, and crypto, so your paper P&L covers all of them. You don't need a second platform, a second set of keys, or a second order router.

## Important considerations at launch

- **Paper trading only**: Event contracts are currently limited to simulated cash and fills. Stay tuned for live trading.
- **API only**: Orders can only be placed through the Trading API. You can view, cancel, and liquidate positions in your dashboard, but you can't place new orders. We plan to provide event contracts through the dashboard in the coming months.
- **Cash only**: You can only buy event contracts with settled cash in your account. Margin is not supported.
- **Whole contracts only**: Orders must be for a whole number of contracts.
- **Settlement**: Here "settlement" means market resolution (Yes, No, or scalar). Settles may take up to 24 hours to reflect in your account.

## Get started with prediction markets

1. [Sign in to your Alpaca Trading API account](https://app.alpaca.markets/account/login?ref=alpaca.markets) and switch to your paper account.
2. [Read the prediction markets API docs ](https://docs.alpaca.markets/us/docs/prediction-markets?ref=alpaca.markets)
3. [Prediction market FAQs](https://docs.alpaca.markets/us/docs/prediction-markets-faqs?ref=alpaca.markets)

Have questions? Contact us at [support@alpaca.markets](mailto:support@alpaca.markets)

---

References:

1. [Building the next-generation financial exchange: Kalshi raises $1 billion at a $40 billion valuation](https://news.kalshi.com/p/kalshi-series-g-40-billion-valuation?ref=alpaca.markets), Kalshi, October 29, 2026
2. [Prediction Markets Could Hit $10T Volume by 2035, Bernstein Says](https://coinmarketcap.com/academy/article/prediction-markets-10t-volume-2035-bernstein-forecast?ref=alpaca.markets), CoinMarketCap, October 2026

*\*Subject to eligibility*

*Disclosures: Prediction markets paper trading is simulated and uses virtual funds only. No actual trades are executed, and no real profits or losses are realized. Simulated trading may not accurately reflect actual market conditions, and simulated performance is not necessarily indicative of future results.*

*Futures and cleared swaps trading is offered by Alpaca Derivatives LLC, a registered Futures Commission Merchant with the Commodity Futures Trading Commission (CFTC) and a Member of the National Futures Association (*[*NFA*](https://www.nfa.futures.org/BasicNet/basic-profile.aspx?nfaid=LMD12CTZA2Y%3D&ref=alpaca.markets)*).*
```
