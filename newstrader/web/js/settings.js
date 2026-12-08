// Settings tab: every option, saved to config.json. Also Sources and API Keys.
document.addEventListener("alpine:init", () => {
  const F = (key, label, type, extra = {}) => ({ key, label, type, ...extra });

  const SECTIONS = [
    {
      id: "trading", label: "Trading", fields: [
        F("trading.auto_trade", "Auto-trade", "toggle", { help: "When off, signals are still recorded and alerted, but no orders are placed." }),
        F("trading.buy_threshold", "Buy threshold", "number", { min: 1, max: 100, suffix: "confidence", help: "Bullish signals at or above this confidence are bought automatically." }),
        F("trading.review_threshold", "Manual review threshold", "number", { min: 0, max: 100, suffix: "confidence", help: "Signals between this and the buy threshold send a 'manual review' alert instead." }),
        F("trading.stop_loss_pct", "Stop-loss", "number", { min: 0.1, max: 50, step: 0.1, suffix: "%", help: "Every buy is a bracket order with this stop-loss below the entry price." }),
        F("trading.take_profit_pct", "Take-profit", "number", { min: 0.1, max: 200, step: 0.1, suffix: "%", help: "...and this take-profit above the entry price." }),
        F("trading.sell_on_bearish", "Sell on bearish signal", "toggle", { help: "If a bearish signal clears the buy threshold and you hold the stock, close the position." }),
        F("trading.allow_shorting", "Allow short selling", "toggle", { help: "Bearish signals open a short (bracket order) when you don't hold the stock. Off by default." }),
        F("trading.data_feed", "Market data feed", "select", { alpacaOnly: true, options: { iex: "IEX (free)", sip: "SIP (paid Alpaca data plan)" }, help: "Alpaca only - the built-in simulator uses free Yahoo Finance prices." }),
        F("trading.max_chase_pct", "Don't chase moves bigger than", "number", { min: 0, max: 50, step: 0.5, suffix: "%", help: "If the price already moved this much in the signal's direction since the news came out, the signal goes to manual review instead of being bought - the move may already be over. 0 = off." }),
        F("trading.max_news_age_minutes", "Fresh data only: news no older than", "number", { min: 0, max: 1440, suffix: "minutes", help: "A signal is only bought automatically while its news is at most this old - older news is probably priced in, so it goes to manual review. If NewsTrader can't tell when the news came out, it goes to manual review too (it never trades blind). 0 = off." }),
        F("trading.max_price_age_seconds", "Fresh data only: price no older than", "number", { min: 0, max: 3600, suffix: "seconds", help: "The price an order is sized on (and the don't-chase check uses) must be at most this old, or the signal goes to manual review. Quiet stocks on the free IEX feed can go a while without a trade - raise this if too many signals stop here. 0 = off." }),
      ],
    },
    {
      id: "risk", label: "Risk controls", fields: [
        F("risk.max_dollars_per_trade", "Max $ per trade", "number", { min: 1, step: 50, prefix: "$" }),
        F("risk.max_pct_per_stock", "Max % of account in one stock", "number", { min: 0.1, max: 100, step: 0.5, suffix: "%" }),
        F("risk.max_open_positions", "Max open positions", "number", { min: 1, max: 200 }),
        F("risk.daily_loss_limit_usd", "Daily loss limit", "number", { min: 1, step: 50, prefix: "$", help: "When today's loss reaches this, the bot stops trading until the next trading day." }),
        F("risk.ticker_cooldown_minutes", "Cooldown per ticker", "number", { min: 0, max: 10080, suffix: "minutes", help: "Don't trade the same stock again within this many minutes." }),
        F("risk.market_hours_only", "Market hours only", "toggle", { help: "Only trade 9:30am-4:00pm ET. If off, orders sent while the market is closed are queued by Alpaca for the next open (bracket orders can't trade pre/after-market)." }),
        F("risk.min_share_price", "Minimum share price", "number", { min: 0, step: 0.5, prefix: "$", help: "Skip penny stocks below this price." }),
        F("risk.blacklist", "Blacklist (never trade)", "list", { placeholder: "e.g. GME, AMC", help: "Comma-separated tickers. Stocks only - crypto has its own list (Settings -> Crypto)." }),
        F("risk.whitelist", "Whitelist (only trade these)", "list", { placeholder: "empty = every stock allowed", help: "Leave empty to allow everything. Stocks only - crypto has its own list (Settings -> Crypto)." }),
      ],
    },
    {
      id: "ai", label: "AI engine", fields: [
        F("ai.engine", "AI engine", "select", { optionsFrom: "engines", help: "Local = free machine learning on this computer (FinBERT reads the wording; a model you train on price history checks it). Claude = reads context better but costs money per story and needs an Anthropic key." }),
        F("ml.sentiment_model", "Sentiment model", "select", { local: true, options: { finbert: "FinBERT (recommended - one-time ~110 MB download)", lexicon: "Built-in word list (no download, crude - confidence capped at 79)" } }),
        F("ml.use_trained_model", "Use the price-trained model", "select", { local: true, options: { auto: "Auto - only if it passed its test", always: "Always (even if it didn't pass)", never: "Never - sentiment only" }, help: "Train it in the Backtest tab -> Local ML model. Its confidence is a tested probability, so it is usually lower than sentiment-only confidence." }),
        F("ml.event_rules", "Recognise news events", "toggle", { local: true, help: "Spots concrete events - earnings beats and misses, guidance changes, buyouts (good for the company being bought), FDA decisions, analyst upgrades and downgrades, share offerings, buybacks, lawsuits - and works out which company each one is good or bad for. Recaps of moves that already happened, opinion pieces and unconfirmed reports get lower confidence." }),
        F("ml.country_etfs", "International news -> country ETFs", "toggle", { local: true, help: "News about a country's economy (e.g. 'Bank of Japan raises rates') can create signals for US-listed country funds such as EWJ (Japan) or FXI (China). These always go to manual review." }),
        F("ml.sentiment_only_trading", "Sentiment-only signals can auto-buy", "select", { local: true, options: { auto: "Yes - unless a trained price model found wording doesn't predict moves", always: "Yes, always", review: "No - manual review only" }, help: "When no price model is in use, confidence is FinBERT's reading of the wording - not a tested prediction of the price. While LIVE (real-money) trading is on, these signals always go to manual review." }),
        F("ml.train_days", "Training history", "number", { local: true, min: 30, max: 730, suffix: "days", help: "More history = more examples to learn from (and a longer first download)." }),
        F("ml.train_horizon_minutes", "Measure each stock's move over", "select", { local: true, numeric: true, options: { 30: "30 minutes", 60: "1 hour", 120: "2 hours" } }),
        F("ml.train_min_move_pct", "Smallest move that counts", "number", { local: true, min: 0, max: 5, step: 0.05, suffix: "% vs S&P 500", help: "Headlines after which the stock moved less than this (compared with the market) are left out of training." }),
        F("ml.train_max_articles", "Max headlines to download", "number", { local: true, min: 500, max: 100000, step: 500 }),
        F("ml.use_student", "Use the student model", "toggle", { local: true, help: "Shared training (Backtest -> Local ML model): a small, fast model that learned from Pro AI's labels. It only replaces FinBERT's reading of stories with no news event recognised (those signals always go to manual review), and it can only lower the confidence of an event it disagrees with. Nothing changes until a student model is trained." }),
        F("ml.shared_labels_pull", "Get everyone's labels once a day", "toggle", { local: true, help: "Downloads new label files that other NewsTrader users shared on GitHub (checked before they're kept). Only labels come down - nothing is uploaded unless you click Share my labels." }),
        F("ai.model", "Claude model", "select", { claude: true, optionsFrom: "claude_models" }),
        F("ai.effort", "Thinking effort", "select", { claude: true, options: { low: "Low (fast, cheapest)", medium: "Medium", high: "High (slowest, most thorough)" }, help: "Sonnet/Opus only. Higher = more careful but slower and more expensive." }),
        F("ai.daily_spend_cap_usd", "Daily Claude spend cap", "number", { claude: true, min: 0, step: 1, prefix: "$", help: "When today's estimated API cost reaches this, Claude calls stop until tomorrow." }),
        F("ai.max_calls_per_minute", "Max Claude calls per minute", "number", { claude: true, min: 1, max: 300 }),
        F("ai.analyze_keyword_only", "Analyse macro news with no company named", "toggle", { claude: true, help: "e.g. 'Fed cuts rates' - Claude may pick an affected stock or ETF." }),
        F("ai.use_refusal_fallback", "Refusal fallback (Sonnet 5.5)", "toggle", { claude: true, help: "If Claude declines a request for safety reasons, Anthropic retries it on a fallback model automatically." }),
        F("ai.max_concurrent_calls", "Stories analysed at the same time", "number", { min: 1, max: 10 }),
        F("ai.story_dedupe_minutes", "Same-story window", "number", { min: 0, max: 240, suffix: "minutes", help: "The same headline from several sources within this window is analysed only once." }),
        F("ai.story_similarity", "Same-story similarity", "number", { min: 0.3, max: 1, step: 0.05, help: "How similar two headlines must be to count as the same story (0.3 = loose, 1 = identical)." }),
        F("ai.signal_dedupe_minutes", "Same-signal window", "number", { min: 0, max: 240, suffix: "minutes", help: "Same ticker + direction within this window counts as one signal (traded at most once)." }),
        F("ai.max_signals_per_item", "Max stocks per story", "number", { min: 1, max: 5 }),
      ],
    },
    {
      id: "pro_ai", label: "Pro AI (for strong PCs)", fields: [
        F("ai.pro_ai.enabled", "Use Pro AI", "toggle", { help: "A bigger AI that runs on your graphics card for free and reads the stories the main engine finds hard. Set it up above first (one-time download)." }),
        F("ai.pro_ai.mode", "What Pro AI may do", "select", { options: { watch: "Watch only (recommended) - it records its calls, never trades or alerts", judge: "Judge hard cases - it can send signals to manual review" }, help: "Start with Watch only and compare it with the main engine in Performance -> By AI engine. Judge: when Pro AI disagrees with a signal on a hard story, the signal waits for you instead of being traded (a sell of a stock you hold never waits), and Pro AI can suggest a signal the main engine missed (also for you to approve). Pro AI never places a trade by itself." }),
        F("ai.pro_ai.model", "Model", "select", { optionsFrom: "pro_ai_models", help: "Auto picks the biggest model that fits your graphics card next to TV transcription. A model that doesn't fit spills onto the processor and gets much slower." }),
        F("ai.pro_ai.scope", "Stories it reads", "select", { options: { hard: "Only the hard ones (recommended)", all: "Every story that names a company" }, help: "Hard ones: live TV, market-wide news (rates, inflation, tariffs), news that isn't in English, and stories where the main engine only saw the wording or saw nothing." }),
        F("ai.pro_ai.max_wait_seconds", "Skip a story after", "number", { min: 5, max: 120, suffix: "seconds", help: "When Pro AI is busy, newer stories go first and a story that waited this long is skipped. In Judge mode a signal waits at most this long for Pro AI before the main engine's call stands." }),
        F("ai.pro_ai.keep_tv_memory_free", "Keep room for TV transcription", "toggle", { help: "Leaves enough graphics memory free for live-TV speech-to-text when TV sources are on." }),
        F("ai.pro_ai.label_while_market_open", "Label old news while the market is open", "toggle", { help: "Off (recommended): Label old news pauses from just before 9:30am ET until the 4:00pm close, so it never slows live trading." }),
        F("ai.pro_ai.build", "Server version", "select", { optionsFrom: "pro_ai_builds", help: "Leave on Auto. It is matched to your graphics card and driver." }),
      ],
    },
    {
      id: "transcription", label: "Transcription", fields: [
        F("transcription.enabled", "Transcribe live streams", "toggle"),
        F("transcription.max_concurrent_streams", "Max streams at once", "number", { min: 1, max: 12 }),
        F("transcription.model", "Whisper model", "select", { optionsFrom: "whisper_models", help: "large-v3 is the most accurate (~3 GB download on first use). large-v3-turbo is ~4x faster with nearly the same accuracy (recommended on a Mac)." }),
        F("transcription.device", "Device", "select", { options: { cuda: "NVIDIA GPU (CUDA)", mlx: "Apple GPU (Mac with M-series chip)", cpu: "CPU (slow)", auto: "Auto (best available)" } }),
        F("transcription.compute_type", "Precision", "select", { options: { float16: "float16 (recommended for RTX 50)", int8_float16: "int8_float16", int8: "int8 (CPU / Mac)", float32: "float32" }, help: "NVIDIA GPUs only. The Apple GPU ignores this; CPUs always use int8." }),
        F("transcription.language", "Language", "select", { optionsFrom: "languages", help: "The language most streams speak. Each stream can override this (Settings -> News sources), and can translate to English." }),
        F("transcription.beam_size", "Beam size", "number", { min: 1, max: 10, help: "Higher = slightly more accurate, slower." }),
        F("transcription.chunk_seconds", "Audio chunk length", "number", { min: 3, max: 30, suffix: "seconds" }),
        F("transcription.vad_min_silence_ms", "Silence that splits speech", "number", { min: 100, max: 3000, suffix: "ms" }),
        F("transcription.analysis_window_seconds", "Transcript context analysed", "number", { min: 15, max: 300, suffix: "seconds" }),
        F("transcription.analysis_debounce_seconds", "Wait for sentence to finish", "number", { min: 0, max: 60, suffix: "seconds", help: "After a company is mentioned on TV, wait this long before the AI reads the clip. Shorter = faster trades, longer = more of the sentence. Default 4." }),
        F("transcription.cookies_from_browser", "YouTube cookies from browser", "select", { options: { "": "None", chrome: "Chrome", edge: "Edge", firefox: "Firefox", brave: "Brave", safari: "Safari (Mac)" }, help: "Only if YouTube says 'Sign in to confirm you're not a bot'. On a Mac, Chrome asks for Keychain access and Safari needs Full Disk Access for NewsTrader." }),
      ],
    },
    {
      id: "alerts", label: "Alerts", fields: [
        F("alerts.desktop_enabled", "Desktop pop-ups (Windows / Mac)", "toggle"),
        F("alerts.discord_enabled", "Discord", "toggle", { help: "Needs a webhook URL in API Keys." }),
        F("alerts.ntfy_enabled", "Phone alerts (ntfy)", "toggle", { help: "Sends the same alerts to your phone through the free ntfy app. Set it up below: create your topic, then subscribe to it in the app." }),
        F("alerts.ntfy_server", "ntfy server", "text", { placeholder: "https://ntfy.sh", help: "Leave this as https://ntfy.sh. Only change it if you run your own ntfy server (https only)." }),
        F("alerts.on_trade_placed", "Trade placed", "toggle"),
        F("alerts.on_trade_filled", "Trade filled / closed", "toggle"),
        F("alerts.on_manual_review", "Manual review signals", "toggle"),
        F("alerts.on_error", "Errors", "toggle"),
        F("alerts.on_daily_loss_limit", "Daily loss limit hit", "toggle"),
        F("alerts.on_spend_cap", "Claude spend cap hit", "toggle"),
        F("alerts.on_kill_switch", "Kill switch used", "toggle"),
        F("alerts.on_market_spike", "Sudden price spikes", "toggle", { help: "A watched stock jumps or drops fast on unusual volume (see Settings -> Market monitor)." }),
        F("alerts.on_market_move", "Big market-wide moves", "toggle", { help: "The S&P 500, Nasdaq, small caps or Dow (via their ETFs) move sharply." }),
      ],
    },
    {
      id: "market", label: "Market monitor", fields: [
        F("market.enabled", "Watch the market", "toggle", { help: "Checks prices about once a minute for sudden spikes and big market-wide moves, and shows today's top movers on the Market tab." }),
        F("market.scan_seconds", "Check every", "number", { min: 15, max: 600, suffix: "seconds" }),
        F("market.spike_window_minutes", "Spike = a move within", "select", { numeric: true, options: { 1: "1 minute", 5: "5 minutes", 15: "15 minutes" } }),
        F("market.spike_pct", "Spike size", "number", { min: 0.5, max: 50, step: 0.5, suffix: "%", help: "How much the price must move within that time." }),
        F("market.volume_ratio", "On volume at least", "number", { min: 1, max: 100, step: 0.5, suffix: "x normal", help: "Compared with the stock's usual volume for that many minutes. Free IEX data only sees part of all trading, so volume is a rough guide." }),
        F("market.min_price", "Ignore stocks under", "number", { min: 0, step: 0.5, prefix: "$" }),
        F("market.watch_positions", "Watch stocks I hold", "toggle"),
        F("market.watch_signals_minutes", "Watch stocks with signals in the last", "number", { min: 0, max: 1440, suffix: "minutes", help: "0 = don't." }),
        F("market.watch_movers", "Watch today's top movers", "toggle", { help: "Alpaca's list of the day's biggest gainers, losers and most active stocks." }),
        F("market.movers_top", "Top movers to include", "number", { min: 5, max: 50 }),
        F("market.watchlist", "Always watch", "list", { placeholder: "e.g. AAPL, NVDA, TSLA", help: "Comma-separated tickers." }),
        F("market.max_symbols", "Max stocks watched", "number", { min: 10, max: 400 }),
        F("market.index_symbols", "Market gauges", "list", { help: "ETFs that track the whole market: SPY = S&P 500, QQQ = Nasdaq 100, IWM = small caps, DIA = Dow." }),
        F("market.world_symbols", "World markets", "list", { help: "US-listed country ETFs, e.g. EWJ = Japan, FXI = China, EWG = Germany, EWU = UK, INDA = India, EWZ = Brazil, EZU = Eurozone, EWY = South Korea." }),
        F("market.market_move_pct", "Market move alert", "number", { min: 0.2, max: 10, step: 0.1, suffix: "% in 15 min" }),
        F("market.market_day_step_pct", "...and every", "number", { min: 0.5, max: 10, step: 0.5, suffix: "% on the day" }),
        F("market.extended_hours", "Also before/after market hours", "toggle", { help: "4am-9:30am and 4pm-8pm ET. Fewer trades then, so more false alarms." }),
        F("market.lookup_news", "Look up the news behind a spike", "toggle"),
        F("market.alert_cooldown_minutes", "Don't re-alert the same stock for", "number", { min: 1, max: 1440, suffix: "minutes" }),
        F("market.max_alerts_per_scan", "Max alerts per check", "number", { min: 1, max: 20 }),
      ],
    },
    {
      id: "charts", label: "Charts", fields: [
        F("chart.confirm", "Check news signals against the chart", "select", { options: { soft: "Soft (recommended) - the chart nudges the confidence", strict: "Strict - a chart that disagrees sends it to manual review", off: "Off - don't look at the chart" }, help: "Before a news signal is traded, NewsTrader reads the stock's chart. If the move already happened (RSI over 80, or far above VWAP) it goes to manual review instead - like \"don't chase\". A chart that agrees adds a few points of confidence (never enough to turn a manual review into an automatic trade); one that disagrees takes some off (Strict: sends it to manual review). Selling a stock you hold is never held back by the chart." }),
        F("chart.signals", "Signals from the chart alone", "select", { options: { watch: "Watch only (recommended) - recorded and scored, never traded or alerted", review: "Manual review - you approve or dismiss each one", off: "Off" }, help: "About once a minute while the market is open, NewsTrader reads the chart of every stock the market monitor watches and looks for breakouts, flags, double bottoms and the like on heavy volume. Watch only lets Performance -> By AI engine show whether they work before you trust them. They are never traded by themselves." }),
      ],
    },
    {
      id: "crypto", label: "Crypto", fields: [
        F("crypto.enabled", "Trade crypto (paper)", "toggle", { help: "Bitcoin, Ether, Solana... through your Alpaca paper account, day and night, every day. News about these coins can then make signals and trades. Off by default." }),
        F("crypto.symbols", "Coins", "list", { placeholder: "BTC/USD, ETH/USD, SOL/USD", help: "Comma-separated pairs priced in US dollars. Only coins Alpaca lists as tradable are used." }),
        F("crypto.max_per_trade", "Max $ per crypto trade", "number", { min: 1, step: 50, prefix: "$", help: "Crypto is bought by dollar amount (a fraction of a coin is fine). Also capped by 'Max % of account in one stock' and by your cash - crypto can't be bought on margin." }),
        F("crypto.stop_loss_pct", "Safety stop", "number", { min: 0.1, max: 50, step: 0.1, suffix: "% below the buy", help: "Placed at Alpaca as soon as a buy fills, so it works even while NewsTrader is closed. It's a stop-limit order (its limit is 0.5% lower): if the price crashes through it too fast to fill, NewsTrader sells at market when it sees that - while it's open." }),
        F("crypto.take_profit_pct", "Take-profit", "number", { min: 0.1, max: 200, step: 0.1, suffix: "% above the buy", help: "Alpaca can't hold a take-profit next to the safety stop for crypto, so NewsTrader watches the price about every 15 seconds while it's open: at the target it cancels the safety stop and sells. While NewsTrader is closed, only the safety stop works." }),
        F("crypto.trade_on_news", "Trade crypto on news automatically", "toggle", { help: "Off = crypto news signals wait for your approval (Manual review in the Signals tab) instead of being traded." }),
      ],
    },
    {
      id: "solana", label: "Solana (paper)", fields: [
        F("solana.enabled", "Run the Solana paper desk", "toggle", { help: "PAPER ONLY: pretend SOL, never a real trade. It watches brand-new Solana memecoins, runs every coin the trigger picks through the 7-gate checklist and makes pretend buys and sales. Off = no internet calls at all." }),
        F("solana.order_sol", "Paper buy size", "number", { min: 0.001, step: 0.01, suffix: "SOL", help: "Each paper buy (half this when nobody knows the coin's creator)." }),
        F("solana.starting_sol", "Paper wallet starts with", "number", { min: 0.1, step: 1, suffix: "SOL", help: "Used when the paper wallet is reset (Solana (paper) tab)." }),
        F("solana.max_open_positions", "Max open paper positions", "number", { min: 1, max: 50 }),
        F("solana.daily_loss_limit_sol", "Daily paper loss limit", "number", { min: 0.01, step: 0.1, suffix: "SOL", help: "When today's paper loss (sold and still open) reaches this, no new paper buys until midnight UTC." }),
        F("solana.stop_loss_pct", "Stop-loss", "number", { min: 0.5, max: 100, step: 0.5, suffix: "% of the SOL paid", help: "Sold when a quote to sell it all gives this much less than the SOL paid." }),
        F("solana.trail_start_pct", "Trailing stop starts at", "number", { min: 1, step: 1, suffix: "% up" }),
        F("solana.trail_pct", "Trailing stop distance", "number", { min: 1, max: 100, step: 1, suffix: "% below the best", help: "Once a position was up enough, it's sold when it falls this far below its best value." }),
        F("solana.time_stop_hours", "Time stop", "number", { min: 0.25, max: 168, step: 0.25, suffix: "hours", help: "Sold after this long, whatever happened." }),
        F("solana.haircut_pct", "Paper fill haircut", "number", { min: 0, max: 50, step: 0.5, suffix: "%", help: "Every paper buy and sale fills this much worse than Jupiter's quote. Real trades are usually worse still: bots get in first and transactions fail." }),
        F("solana.fee_sol", "Fee per paper transaction", "number", { min: 0, max: 1, step: 0.0001, suffix: "SOL" }),
        F("solana.poll_seconds", "Check new pools every", "number", { min: 30, max: 600, suffix: "seconds" }),
        F("solana.min_age_minutes", "Trigger: pool at least", "number", { min: 0, max: 1440, suffix: "minutes old" }),
        F("solana.max_age_minutes", "...and at most", "number", { min: 1, max: 1440, suffix: "minutes old" }),
        F("solana.min_liquidity_usd", "Trigger: money in the pool at least", "number", { min: 0, step: 1000, prefix: "$", help: "Also Gate 3's minimum (checked again just before a paper buy)." }),
        F("solana.min_buys_5m", "Trigger: buys in 5 minutes", "number", { min: 0, suffix: "or more" }),
        F("solana.min_buyers_5m", "Trigger: different buyers in 5 minutes", "number", { min: 0, suffix: "or more" }),
        F("solana.min_buy_sell_ratio", "Trigger: buys per sell", "number", { min: 0, step: 0.1, suffix: "or more" }),
        F("solana.min_change_5m_pct", "Trigger: price up in 5 minutes at least", "number", { min: -100, step: 1, suffix: "%" }),
        F("solana.max_change_5m_pct", "...and at most", "number", { min: -100, step: 1, suffix: "%", help: "A coin that already shot up more than this is left alone." }),
        F("solana.min_fdv_usd", "Trigger: fully diluted value at least", "number", { min: 0, step: 1000, prefix: "$" }),
        F("solana.max_fdv_usd", "...and at most", "number", { min: 0, step: 100000, prefix: "$" }),
        F("solana.max_round_trip_loss_pct", "Gate 2: buy-then-sell loss under", "number", { min: 0.5, max: 100, step: 0.5, suffix: "%" }),
        F("solana.max_transfer_fee_pct", "Gate 2: transfer fee at most", "number", { min: 0, max: 100, step: 0.5, suffix: "% (and nobody may change it)" }),
        F("solana.min_lp_locked_pct", "Gate 3: liquidity burned or locked", "number", { min: 0, max: 100, step: 1, suffix: "% or more" }),
        F("solana.min_lock_days", "Gate 3: a lock opens no sooner than", "number", { min: 0, max: 3650, suffix: "days" }),
        F("solana.max_order_pct_of_pool", "Gate 3: your buy at most", "number", { min: 0.1, max: 100, step: 0.1, suffix: "% of the pool" }),
        F("solana.max_top10_pct", "Gate 4: top 10 real holders under", "number", { min: 1, max: 100, suffix: "%" }),
        F("solana.max_single_holder_pct", "Gate 4: one holder at most", "number", { min: 1, max: 100, suffix: "%" }),
        F("solana.max_creator_launches_24h", "Gate 5: creator launches in 24 h fails at", "number", { min: 1, max: 1000, suffix: "coins" }),
        F("solana.max_chase_pct", "Gate 6: price run-up since spotted at most", "number", { min: 0, max: 1000, suffix: "%" }),
        F("solana.max_price_impact_pct", "Gate 6: the buy moves the price at most", "number", { min: 0.1, max: 100, step: 0.1, suffix: "%" }),
        F("solana.max_evidence_age_seconds", "Gate 7: evidence at most", "number", { min: 2, max: 120, suffix: "seconds old" }),
        F("solana.rpc_url", "Your own Solana RPC (optional)", "text", { placeholder: "https://... (empty = the free public one)", help: "Only the host is ever shown or logged. With one set, the coin is read from it and its holder list is checked too (the free public one refuses that question)." }),
      ],
    },
    {
      id: "display", label: "Display", fields: [
        F("ui.time_zone", "Show times in", "select", { options: { local: "This computer's time zone", market: "New York time (ET, the US market)", utc: "UTC" } }),
        F("ui.check_updates", "Tell me when a new version is out", "toggle", { help: "Checks GitHub once a day and shows a banner when a new version is out. In the ready-made app, its Update now button installs it and restarts NewsTrader - only when you click it." }),
      ],
    },
  ];

  const getPath = (obj, path) => path.split(".").reduce((o, k) => (o == null ? undefined : o[k]), obj);
  const setPath = (obj, path, value) => {
    const parts = path.split(".");
    const last = parts.pop();
    const target = parts.reduce((o, k) => (o[k] = o[k] || {}), obj);
    target[last] = value;
  };

  Alpine.data("settingsTab", () => ({
    sections: SECTIONS,
    section: "trading",
    form: null,
    original: "",
    meta: {},
    errors: [],
    saving: false,
    alertTesting: false,
    alertResult: "",
    proFits: {},  // Pro AI model -> fits this PC's graphics memory (filled in by the Pro AI card)

    async testAlert() {
      this.alertTesting = true; this.alertResult = "";
      try {
        const r = await NT.api.post("/alerts/test");
        const d = r.discord === true ? "Discord: sent ✓" : (r.discord ? "Discord: " + r.discord : "Discord: not set up");
        const w = r.desktop ? "Desktop pop-up: shown ✓" : "Desktop pop-up: not available on this system";
        const p = r.ntfy === true ? " · Phone: sent ✓" : (r.ntfy ? " · Phone: " + r.ntfy : "");
        this.alertResult = `${w} · ${d}${p}`;
      } catch (e) { Alpine.store("nt").error(e, "Test alert failed"); }
      finally { this.alertTesting = false; }
    },

    async init() {
      window.addEventListener("nt:settings-section", (e) => { this.section = e.detail; });
      await this.load();
      window.addEventListener("nt:settings_changed", () => { if (!this.dirty) this.load(); });
    },

    async load() {
      try {
        const res = await NT.api.get("/settings");
        this.meta = res.meta;
        const form = res.settings;
        for (const sec of SECTIONS) for (const f of sec.fields) {
          if (f.type === "list") setPath(form, f.key, (getPath(form, f.key) || []).join(", "));
        }
        this.form = form;
        this.original = JSON.stringify(form);
        this.errors = [];
      } catch (e) { Alpine.store("nt").error(e, "Couldn't load settings"); }
    },

    get dirty() { return this.form !== null && JSON.stringify(this.form) !== this.original; },
    get(path) { return this.form ? getPath(this.form, path) : undefined; },
    set(path, value) { setPath(this.form, path, value); },
    num(path, value) { const n = parseFloat(value); this.set(path, isNaN(n) ? value : n); },
    options(f) {
      if (f.options) return f.options;
      const src = this.meta[f.optionsFrom];
      if (Array.isArray(src)) return Object.fromEntries(src.map((x) => [x, x]));
      const opts = { ...(src || {}) };
      const cur = this.get(f.key);
      if (cur !== undefined && cur !== null && !(cur in opts)) opts[cur] = cur + " (custom)";
      if (f.optionsFrom === "pro_ai_models") {
        for (const [k, fits] of Object.entries(this.proFits || {})) {
          if (opts[k] && fits !== null) opts[k] += fits ? " - fits this PC" : " - too big for this PC";
        }
      }
      return opts;
    },
    get currentSection() { return SECTIONS.find((s) => s.id === this.section); },
    visible(f) {
      if (f.alpacaOnly) return this.get("trading.broker") !== "simulator";
      const engine = this.get("ai.engine");
      if (f.local) return engine === "local";
      if (f.claude) return engine === "claude";
      return true;
    },
    pick(f, value) { if (f.numeric) this.num(f.key, value); else this.set(f.key, value); },

    async save() {
      this.saving = true;
      this.errors = [];
      const switching = this.brokerChanged;
      try {
        const payload = JSON.parse(JSON.stringify(this.form));
        await NT.api.put("/settings", payload);
        await this.load();
        Alpine.store("nt").toast("success", "Settings saved", switching ? "Switching where trades go..." : "");
        if (switching) setTimeout(() => this.loadAccount(), 2500);  // the trader reconnects in the background
      } catch (e) {
        this.errors = e.details && e.details.length ? e.details : [e.message];
        Alpine.store("nt").toast("error", "Settings not saved", "Fix the highlighted problems.");
      } finally { this.saving = false; }
    },

    discard() { this.form = JSON.parse(this.original); this.errors = []; },

    // ---- Settings -> Trading: where trades go, the built-in simulator, trading styles ----
    resetOpen: false,
    resetPhrase: "",
    resetBusy: false,
    brokerChoices: [["auto", "Automatic"], ["alpaca", "Alpaca paper account"], ["simulator", "Built-in simulator"]],
    get brokerHelp() {
      return {
        auto: "Your Alpaca paper account when its keys are set (Settings -> API keys), otherwise the built-in simulator. Recommended.",
        alpaca: "Always your Alpaca paper account (free at app.alpaca.markets). Without its keys nothing is traded.",
        simulator: "Always the built-in simulator: fake money at real (free) prices, no account or sign-up - even if you have Alpaca keys.",
      }[this.get("trading.broker")] || "";
    },
    get brokerChanged() {
      try { return this.form && JSON.parse(this.original).trading.broker !== this.get("trading.broker"); } catch (e) { return false; }
    },
    get accountBadge() {
      const a = this.meta.account || {};
      if (a.live) return { label: "LIVE", cls: "live" };
      if (a.in_use === "simulator") return { label: "SIMULATED", cls: "sim" };
      if (a.in_use) return { label: "PAPER", cls: "paper" };
      return { label: "NOT CONNECTED", cls: "" };
    },
    get accountLine() {
      const a = this.meta.account || {};
      if (a.live) return "LIVE trading is on - real money goes through Alpaca whatever is picked here.";
      if (a.in_use === "simulator" && a.simulator) {
        const sim = a.simulator;
        const eq = sim.equity !== null && sim.equity !== undefined ? ` · worth ${NT.fmt.money(sim.equity)} now` : "";
        const err = sim.data_error ? ` · free prices not answering right now (${sim.data_error})` : "";
        return `Trades go to the built-in simulator, account ${sim.account_number}, started ${NT.fmt.dateTime(sim.created_at)} with ${NT.fmt.money(sim.starting_cash, 0)}${eq}. Prices: ${sim.data}${err}.`;
      }
      if (a.in_use) return `Trades go to ${a.label}.`;
      if (a.setting === "alpaca" && !a.has_alpaca_keys) return "Not connected: Alpaca is picked, but there are no Alpaca paper keys (Settings -> API keys).";
      return "Not connected to a trading account yet.";
    },
    async loadAccount() {
      try { this.meta = { ...this.meta, account: await NT.api.get("/simulator") }; } catch (e) { /* ignore */ }
    },
    openReset() { this.resetPhrase = ""; this.resetOpen = true; },
    async resetSimulator() {
      this.resetBusy = true;
      try {
        const cash = this.get("trading.sim_starting_cash");
        const account = await NT.api.post("/simulator/reset", { phrase: this.resetPhrase.trim(), starting_cash: cash });
        this.meta = { ...this.meta, account };
        const orig = JSON.parse(this.original);  // the starting cash is saved by the reset itself
        orig.trading.sim_starting_cash = cash;
        this.original = JSON.stringify(orig);
        this.resetOpen = false;
        Alpine.store("nt").toast("success", "Simulator reset", `Fresh account with ${NT.fmt.money(cash, 0)} of fake money.`);
        window.dispatchEvent(new CustomEvent("nt:refresh-status"));
      } catch (e) { Alpine.store("nt").error(e, "The simulator was not reset"); }
      finally { this.resetBusy = false; }
    },
    get styleList() { return Object.entries((this.meta.style && this.meta.style.styles) || {}); },
    // the style the form matches right now (edits included), else "custom"
    get liveStyle() {
      if (!this.form) return "";
      for (const [name, p] of this.styleList) {
        let same = true;
        for (const [sec, vals] of Object.entries(p.values)) {
          for (const [key, want] of Object.entries(vals)) {
            const have = getPath(this.form, `${sec}.${key}`);
            if (typeof want === "number" ? Math.abs(Number(have) - want) > 1e-9 : have !== want) same = false;
          }
        }
        if (same) return name;
      }
      return "custom";
    },
    styleName(k) { const p = (this.meta.style && this.meta.style.styles[k]); return p ? p.label : "Custom"; },
    styleClass(k) { return { cautious: "good", normal: "info", aggressive: "warn" }[k] || ""; },
    nowValue(r) {
      const v = this.get(r.key);
      if (v === undefined || v === null || v === "") return "—";
      if (r.kind === "pct") return `${Number(v)}%`;
      if (r.kind === "usd") return NT.fmt.money(v, 0);
      if (r.kind === "min") return `${v} min`;
      if (r.kind === "chart") return { off: "Off", soft: "Soft", strict: "Strict" }[v] || v;
      if (r.kind === "onoff") return v ? "On" : "Off";
      return String(v);
    },
    async applyStyle(name) {
      const p = this.meta.style.styles[name];
      if (this.dirty && !confirm("You have unsaved changes. Using a style discards them - continue?")) return;
      if (!confirm(`Use the ${p.label} style?\n\n${p.description}\n\nIt changes the settings in the table. Short selling stays off.`)) return;
      this.saving = true;
      try {
        await NT.api.post("/presets/apply", { style: name });
        await this.load();
        Alpine.store("nt").toast("success", `${p.label} style in use`);
      } catch (e) { Alpine.store("nt").error(e, "The style wasn't applied"); }
      finally { this.saving = false; }
    },

    async resetDefaults() {
      if (!confirm("Reset ALL settings (except your news sources) to defaults?")) return;
      try { await NT.api.post("/settings/reset"); await this.load(); Alpine.store("nt").toast("success", "Defaults restored"); }
      catch (e) { Alpine.store("nt").error(e); }
    },
  }));

  // ---- Phone alerts through ntfy (Settings -> Alerts) ----
  Alpine.data("phoneAlerts", () => ({
    info: null,
    busy: false,
    result: "",
    copied: false,
    async init() {
      await this.load();
      window.addEventListener("nt:settings_changed", () => this.load());
    },
    async load() {
      try { this.info = await NT.api.get("/alerts/ntfy"); } catch (e) { /* the alerts service isn't running */ }
    },
    async create() {
      if (this.info && this.info.has_topic && !confirm("Make a new topic? Your phone stops getting alerts until you subscribe to the new one in the ntfy app.")) return;
      this.busy = true; this.result = "";
      try {
        this.info = await NT.api.post("/alerts/ntfy/topic");
        Alpine.store("nt").toast("success", "Your topic is ready", "Now subscribe to it in the ntfy app (the steps below).");
      } catch (e) { Alpine.store("nt").error(e, "The topic wasn't created"); }
      finally { this.busy = false; }
    },
    async copy() {
      try { await navigator.clipboard.writeText(this.info.topic); }
      catch (e) { this.$refs.topic.select(); document.execCommand("copy"); }
      this.copied = true;
      setTimeout(() => { this.copied = false; }, 2000);
    },
    async test() {
      this.busy = true; this.result = "";
      try {
        const r = await NT.api.post("/alerts/ntfy/test");
        this.result = r.ok ? "Sent ✓ - it should pop up on your phone in a few seconds." : "Not sent: " + r.detail;
      } catch (e) { Alpine.store("nt").error(e, "Test alert failed"); }
      finally { this.busy = false; }
    },
  }));

  // ---- Sources manager (used in Settings -> Sources) ----
  const CATEGORY_ORDER = ["Live events", "TV", "Business news", "Politics & Trump", "Regulators", "Central banks",
    "Press releases", "Social"];
  const blankDraft = (type = "rss") => ({ type, name: "", url: "", speaker: "", poll_seconds: 30, region: "",
    category: "", language: "", translate: false, live_events: false });

  Alpine.data("sourcesManager", () => ({
    sources: [],
    types: {},
    languages: {},
    engine: "local",
    maxStreams: 4,
    filter: "all",
    region: "all",
    show: "all",
    search: "",
    adding: false,
    editing: null,
    draft: blankDraft(),
    fmt: NT.fmt,

    async init() {
      await this.load();
      window.addEventListener("nt:sources_changed", () => this.load());
      window.addEventListener("nt:status", (e) => {
        const c = e.detail;
        if (!c.component.startsWith("source:")) return;
        const id = c.component.slice(7);
        const s = this.sources.find((x) => x.id === id);
        if (s) s.health = c;
      });
    },
    async load() {
      try {
        const r = await NT.api.get("/sources");
        Object.assign(this, { sources: r.sources, types: r.types, languages: r.languages || {}, engine: r.engine,
          maxStreams: r.max_streams });
      } catch (e) { Alpine.store("nt").error(e, "Couldn't load sources"); }
    },
    get onCount() { return this.sources.filter((s) => s.enabled).length; },
    get regions() { return [...new Set(this.sources.map((s) => s.region).filter(Boolean))].sort(); },
    get categories() {
      const seen = [...new Set(this.sources.map((s) => s.category).filter(Boolean))];
      return seen.sort((a, b) => this.catRank(a) - this.catRank(b) || a.localeCompare(b));
    },
    catRank(c) { const i = CATEGORY_ORDER.indexOf(c); return i < 0 ? 99 : i; },
    get visible() {
      const q = this.search.trim().toLowerCase();
      return this.sources.filter((s) =>
        (this.filter === "all" || s.type === this.filter) &&
        (this.region === "all" || s.region === this.region) &&
        (this.show === "all" || (this.show === "on") === s.enabled) &&
        (!q || `${s.name} ${s.url} ${s.region} ${s.category}`.toLowerCase().includes(q)));
    },
    get groups() {
      const by = {};
      for (const s of this.visible) (by[s.category || "Other"] = by[s.category || "Other"] || []).push(s);
      return Object.entries(by)
        .sort(([a], [b]) => this.catRank(a) - this.catRank(b) || a.localeCompare(b))
        .map(([name, items]) => ({ name, items, on: items.filter((s) => s.enabled).length }));
    },
    groupHelp(name) {
      return {
        "Live events": "only live during press conferences, interviews, hearings",
        "TV": "always-on channels, transcribed live",
        "Politics & Trump": "Trump interviews, tariffs, White House",
        "Regulators": "FDA approvals, SEC, economic data",
        "Press releases": "very busy feeds",
      }[name] || "";
    },
    typeLabel(t) { return { stream: "Live TV", rss: "RSS", social_rss: "Social", x_account: "X (API)", alpaca_news: "Alpaca news" }[t] || t; },
    langBadge(s) {
      const code = s.language;
      if (!code || code === "en") return "";
      if (code === "auto") return s.translate ? "any → EN" : "any language";
      return s.translate && s.type === "stream" ? `${code.toUpperCase()} → EN` : code.toUpperCase();
    },
    claudeOnly(s) { return s.type !== "stream" && s.language && !["en", "auto", ""].includes(s.language) && this.engine === "local"; },
    async toggle(src) {
      try { await NT.api.post(`/sources/${src.id}/toggle`, { enabled: !src.enabled }); src.enabled = !src.enabled; }
      catch (e) { Alpine.store("nt").error(e); }
    },
    async setMany(items, enabled) {
      const n = items.filter((s) => s.enabled !== enabled).length;
      if (enabled && n > 10 && !confirm(`Turn on ${n} sources?`)) return;
      try { await NT.api.post("/sources/toggle-many", { ids: items.map((s) => s.id), enabled }); await this.load(); }
      catch (e) { Alpine.store("nt").error(e); }
    },
    edit(src) {
      this.adding = false;
      this.editing = this.editing && this.editing.id === src.id ? null : JSON.parse(JSON.stringify(src));
    },
    async saveEdit() {
      const e = this.editing;
      const body = { name: e.name, url: e.url, region: e.region, category: e.category, language: e.language,
        translate: e.translate, live_events: e.live_events, speaker: e.speaker, poll_seconds: e.poll_seconds };
      try { await NT.api.put(`/sources/${e.id}`, body); this.editing = null; await this.load(); }
      catch (err) { Alpine.store("nt").error(err, "Couldn't save the source"); }
    },
    async remove(src) {
      if (!confirm(`Remove "${src.name}"?` + (src.builtin ? " (A preset - turning it off keeps it in the list.)" : ""))) return;
      try { await NT.api.del(`/sources/${src.id}`); await this.load(); }
      catch (e) { Alpine.store("nt").error(e); }
    },
    async add() {
      try {
        await NT.api.post("/sources", this.draft);
        Alpine.store("nt").toast("success", "Source added", this.draft.name);
        this.draft = blankDraft(this.draft.type);
        this.adding = false;
        await this.load();
      } catch (e) { Alpine.store("nt").error(e, "Couldn't add source"); }
    },
    urlPlaceholder(type) {
      return { stream: "https://www.youtube.com/@channel/live  (or any stream URL)", rss: "https://example.com/feed.xml",
        social_rss: "RSS feed URL for the account", x_account: "X username, e.g. elonmusk", alpaca_news: "(no URL needed)" }[type];
    },
  }));

  // ---- API keys (Settings -> API Keys) ----
  Alpine.data("keysManager", () => ({
    keys: [],
    envFile: "",
    edits: {},
    saving: false,
    async init() { await this.load(); },
    async load() {
      try { const r = await NT.api.get("/keys"); this.keys = r.keys; this.envFile = r.env_file; this.edits = {}; }
      catch (e) { Alpine.store("nt").error(e, "Couldn't load keys"); }
    },
    get changed() { return Object.keys(this.edits).filter((k) => this.edits[k] !== undefined && this.edits[k] !== ""); },
    isLive(name) { return name.startsWith("ALPACA_LIVE"); },
    async save(clearName = null) {
      const values = {};
      if (clearName) values[clearName] = "";
      else for (const k of this.changed) values[k] = this.edits[k];
      if (!Object.keys(values).length) return;
      this.saving = true;
      try {
        await NT.api.put("/keys", values);
        await this.load();
        Alpine.store("nt").toast("success", clearName ? "Key removed" : "Keys saved", "Saved to " + this.envFile);
        window.dispatchEvent(new CustomEvent("nt:refresh-status"));
      } catch (e) { Alpine.store("nt").error(e, "Keys not saved"); }
      finally { this.saving = false; }
    },
  }));
});
