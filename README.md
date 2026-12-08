# NewsTrader -- Harry

NewsTrader is a desktop app for **Windows and Mac** that:

1. **Watches live news** (about 120 ready-made sources, 25 on by default; turn any on/off in Settings):
   - TV livestreams (Bloomberg, Yahoo Finance, Schwab Network, LiveNOW from FOX, …) and international channels (DW, France 24, NHK World, CNBC-TV18, …). Non-English TV is translated to English as it's transcribed.
   - Live events: White House briefings and Trump remarks, Fed press conferences, C-SPAN, Trump interviews and rallies. These channels only take a transcription slot while they're live.
   - Alpaca/Benzinga real-time news, and RSS feeds (CNBC, MarketWatch, WSJ, Reuters, BBC, FDA, Fed, international business news, …)
   - Social posts (Truth Social)
2. **Transcribes TV audio in real time**. It uses your NVIDIA GPU on Windows, or the Apple GPU on a Mac with an M-series chip.
3. **Decides whether each story is good or bad for a specific stock**, using machine learning that runs free on your own computer:
   - **FinBERT** is a language model trained on financial news. It reads the wording about each company and scores it as positive, negative or neutral.
   - A **price model** that *you* train from free Alpaca history. It learns how stocks actually moved (compared with the S&P 500) in the hour after similar headlines, and it is tested on news it never saw.
   - Optional: switch the engine to **Claude** (paid, needs an Anthropic key). Claude reads context better and argues the bull and bear case before deciding.
4. **Places PAPER trades on Alpaca** when confidence is high enough - or, with no Alpaca account, in the **built-in simulator** (fake money, real prices, no sign-up). Every buy has a stop-loss and take-profit, and strict risk limits apply. Pick a **trading style** (Cautious / Normal / Aggressive), and click any trade for **"Why did it trade?"**.
5. **Tracks whether the AI is actually right.** It checks the price 5 minutes, 1 hour and 1 trading day after every call. It can also **backtest** on historical news.
6. **Watches the market**: sudden price spikes on unusual volume, big moves in the whole market or world markets, and today's top movers, with the news behind them (Market tab and alerts).
7. Optional, off by default: **trades crypto** (Bitcoin, Ether, Solana) on paper through Alpaca, day and night (see [Crypto](#crypto-paper)).
8. Optional, off by default: a **paper-only Solana memecoin desk** that runs brand-new coins through a strict 7-gate
   checklist and makes pretend trades with pretend SOL (see [Solana memecoins (paper)](#solana-memecoins-paper)). It
   has no real-money mode at all.

> ⚠️ **Paper trading only by default.** NewsTrader always starts in **PAPER** mode (fake money). Real-money trading is locked in the code. Unlocking it takes all three of these:
> - separate live keys
> - turning it on in Settings → Live trading
> - typing `I UNDERSTAND THIS USES REAL MONEY`
>
> Even then, it switches back to paper every time the app restarts. NewsTrader is an experiment, not financial advice.

---

## Download the ready-made app (easiest)

You don't need Python to use a release:
1. Download the zip for your computer from the **[Releases page](https://github.com/Harryisadag/newstrader/releases)**:
   - Windows 10 / 11: `windows-x64`
   - Mac with an M-series chip, macOS 15 Sequoia or newer: `mac-apple-silicon`
   - Intel Mac, macOS 15 Sequoia or newer: `mac-intel`
2. Unzip it and open NewsTrader.

[RELEASES.md](RELEASES.md) is the catalogue of every version. It covers what changed, which file to pick, the "Run anyway" / "Open Anyway" steps for apps that aren't from a store, and how to update. To run the latest code instead, or on a Mac with macOS 14 or older, follow the setup below.

## Contents
1. [Setup on Windows (one time, ~20 minutes)](#setup-on-windows-one-time-20-minutes)
2. [Setup on a Mac (one time, ~20 minutes)](#setup-on-a-mac-one-time-20-minutes)
3. [Using NewsTrader](#using-newstrader)
4. [The AI engine: local machine learning or Claude](#the-ai-engine-local-machine-learning-or-claude)
5. [Pro AI (for strong PCs)](#pro-ai-for-strong-pcs)
6. [Shared training](#shared-training)
7. [Charts: patterns and indicators](#charts-patterns-and-indicators)
8. [Crypto (paper)](#crypto-paper)
9. [Solana memecoins (paper)](#solana-memecoins-paper)
10. [The built-in simulator (no Alpaca account needed)](#the-built-in-simulator-no-alpaca-account-needed)
11. [Trading styles: Cautious, Normal, Aggressive](#trading-styles-cautious-normal-aggressive)
12. [Why did it trade?](#why-did-it-trade)
13. [Settings explained](#settings-explained)
14. [How a trade happens](#how-a-trade-happens)
15. [Kill switch and live trading](#kill-switch-and-live-trading)
16. [Make a real app (.exe / .app)](#make-a-real-app-exe--app)
17. [Updating](#updating)
18. [Troubleshooting](#troubleshooting)
19. [Truth Social and X (Twitter)](#truth-social-and-x-twitter)
20. [What it costs](#what-it-costs)
21. [Where your files are](#where-your-files-are)
22. [For developers](#for-developers)

---

## Setup on Windows (one time, ~20 minutes)

You need Windows 10/11, an NVIDIA graphics card for fast transcription (yours is an RTX 5070 Ti), and an internet connection.

### Step 1: Install Python 3.12
1. Go to **https://www.python.org/downloads/** and download the **Python 3.12.x Windows installer (64-bit)**. (3.13 also works; 3.12 is the tested version.)
2. Run it. **On the first screen, tick "Add python.exe to PATH".** Then click **Install Now**.
3. Click **Close** when it's done.

### Step 2: Update your NVIDIA driver
RTX 50-series cards need a 2025-or-newer driver.
1. Open the **NVIDIA App** (or get it at https://www.nvidia.com/en-us/software/nvidia-app/).
2. Go to **Drivers**, install the latest **Game Ready** or **Studio** driver, and restart if asked.

You do **not** need to install the CUDA Toolkit or ffmpeg. NewsTrader installs the CUDA libraries it needs, plus its own copy of ffmpeg, automatically.

### Step 3: Get your keys
See [Getting your keys](#getting-your-keys) below.

### Step 4: Download NewsTrader
- **Easiest:** on the GitHub page click the green **Code** button → **Download ZIP**. Unzip it to an easy place like `C:\NewsTrader`.
  - Don't run it from inside the ZIP.
  - Avoid `C:\Program Files`.
- **Or** with GitHub Desktop: *File → Clone repository → Harryisadag/newstrader*. This makes updating easier.

### Step 5: Start it
1. Open the NewsTrader folder and **double-click `run.bat`**.
2. The first time, it sets everything up. This takes 5–10 minutes and downloads about 1 GB.
   - If Windows SmartScreen pops up, click **More info → Run anyway**.
3. The NewsTrader window opens. The **Welcome** card shows three steps: click **Open API keys**, paste your Alpaca keys, and click **Save keys**. (No Alpaca account yet? Skip this: the [built-in simulator](#the-built-in-simulator-no-alpaca-account-needed) trades with fake money until you add keys.)
4. Go to **Logs → Run diagnostics**. Everything should be green (or yellow for optional things). Each red line tells you how to fix it.

That's it. From now on just double-click `run.bat`. The black window behind the app shows the engine log, and closing it closes NewsTrader.

Two downloads happen once, in the background:
- the FinBERT sentiment model (about 110 MB) when the app first starts
- the speech model (Whisper large-v3, about 3 GB) the first time a TV stream starts

Watch Logs → System status for "Local ML" and "speech-to-text: ready".

---

## Setup on a Mac (one time, ~20 minutes)

Any Mac works.
- **Apple Silicon (M1–M4) on macOS 14 Sonoma or newer:** TV audio is transcribed fast on the Apple GPU.
- **Intel Macs, or macOS 13:** transcription runs on the CPU (slower). Pick a smaller Whisper model in Settings → Transcription.

Everything else works the same.

### Step 1: Install Python 3.12
1. Go to **https://www.python.org/downloads/macos/** and download the **Python 3.12 "macOS 64-bit universal2 installer"**. 3.13 also works. On an Intel Mac, don't use 3.14 yet.
2. Open the downloaded `.pkg` and click through the installer.
3. When it finishes, a Finder window opens. Double-click **Install Certificates.command** in it. This lets Python make secure internet connections.

(If you use Homebrew, `brew install python@3.12` works too.)

### Step 2: Get your keys
See [Getting your keys](#getting-your-keys) below.

### Step 3: Download NewsTrader
On the GitHub page click the green **Code** button → **Download ZIP**. Double-click the ZIP to unzip it, then move the `newstrader` folder somewhere easy, like your **Documents** folder. (Or clone it with GitHub Desktop.)

### Step 4: Start it
1. Open the NewsTrader folder and **double-click `run.command`**.
   - If macOS says it "can't be opened because it is from an unidentified developer", click **Done**. Then open **System Settings → Privacy & Security**, scroll down, and click **Open Anyway** next to `run.command`. Enter your password.
   - If it says "permission denied", open Terminal and type `chmod +x ` (with a space at the end). Drag `run.command` into the Terminal window, then press Enter. This happens when the ZIP was unpacked by a tool that drops file permissions.
2. A Terminal window opens and sets everything up. This takes 5–10 minutes the first time. On an M-series Mac it also installs the Apple-GPU speech engine.
3. The NewsTrader window opens. Paste your Alpaca keys in **Settings → API keys**, then go to **Logs → Run diagnostics**.

From now on just double-click `run.command`. Closing the Terminal window closes NewsTrader.

Desktop pop-ups on a Mac come from "Script Editor". The first time, allow them in **System Settings → Notifications → Script Editor**.

---

## Getting your keys

Keep these private. You paste them into the app (Settings → API keys), which saves them in a `.env` file on your computer.

**Alpaca (paper trading, free) — recommended** (without it, trades go to the [built-in simulator](#the-built-in-simulator-no-alpaca-account-needed))
1. Sign up / log in at **https://app.alpaca.markets**.
2. Top-left, make sure you're in your **Paper** account (not Live).
3. On the right side of the home page find **API Keys** → **Generate New Keys**.
4. Copy the **Key** and the **Secret**. The secret is shown only once.

**Discord webhook (optional, for alerts in Discord)**
1. In Discord, open your server → **Server Settings** → **Integrations** → **Webhooks** → **New Webhook**.
2. Pick the channel for alerts, then **Copy Webhook URL**.

**Phone alerts (optional, free, no account):** no key to get - see [Phone alerts (ntfy)](#phone-alerts-ntfy).

**Anthropic / Claude (optional — only if you switch the AI engine to Claude)**
1. Go to **https://platform.claude.com** and sign in.
2. Under **Billing**, add a little credit. $10 lasts a while (see [costs](#what-it-costs)).
3. Recommended: under **Limits**, set a monthly spending limit as a second safety net.
4. Go to **API Keys** → **Create Key**, then copy it. It starts with `sk-ant-`.

---

## Using NewsTrader

The header always shows:
- **PAPER** (your Alpaca paper account), **SIMULATED** (the built-in simulator) or **LIVE** (real money). Click it for Settings → Trading.
- Market open/closed
- Equity and today's P/L
- The AI engine. With Claude, it shows today's Claude cost vs your cap instead.
- Trading status: **ACTIVE**, **MONITOR ONLY**, **HALTED** (daily loss limit) or **KILLED**
- The big red **KILL SWITCH**

| Tab | What it shows |
|---|---|
| **Live** | One pane per TV stream with the live transcript (on/off switch on each, and a language badge such as DE → EN when it's translated). Live-event channels that are off air wait in a compact row and get a pane when they go live. Headlines from every text source scroll below, tagged with the tickers found and what happened (not relevant, same story, analysed, signal…). |
| **Signals** | Every AI call: ticker, bullish/bearish, confidence, outcome (bought / review / blocked and why), source and one-line reasoning. **Click a signal** for the [Why did it trade?](#why-did-it-trade) card. The news event it recognised (e.g. "Cut its forecast") shows as a blue label, and warnings such as "not confirmed" in orange. A second label says what the chart thought before it was traded ("Chart agrees +4", "Stretched: RSI 84"... see [Charts](#charts-patterns-and-indicators)), and chart signals have a teal **Chart** label. A small grey line says how fast it was (see [How fast is it?](#how-fast-is-it)). The **Manual review** box has **Approve & Buy / Dismiss** buttons. **Test the AI** lets you paste any headline and see what the engine says about each company, including why one came out neutral (never trades). |
| **Market** | The S&P 500, Nasdaq 100, Russell 2000 and Dow (through their ETFs), world markets (Japan, China, Germany, UK, India, Brazil, Europe, Korea), today's top movers, every sudden spike found with the news behind it, and the list of stocks being watched. **Click any stock** for its chart: price with VWAP and support/resistance, indicator labels and the patterns showing now, each explained (see [Charts](#charts-patterns-and-indicators)). |
| **Portfolio** | Account numbers, an account-value chart (1D–1Y), open positions with their stop/target, and open orders. You can close a position or cancel an order by hand. |
| **Trade Log** | Every order (entries, exits, stop-loss/take-profit fills) with realized P/L, and for each news trade how many seconds it took from the news to the order. **Click a trade** for the [Why did it trade?](#why-did-it-trade) card. The last column says which account it was: paper, live or simulated. The totals at the top (closed trades, realized P/L, win rate) only count the account in use, so fake and real money never add up together. **Export CSV** saves it to the exports folder. |
| **Solana (paper)** | The paper-only Solana memecoin desk (off by default): the paper wallet, every coin the trigger picked with its 7 gate lights, paper positions and trades, and the reject audit. See [Solana memecoins (paper)](#solana-memecoins-paper). |
| **Performance** | **Is the AI right?** Win rate by confidence level, by source, by AI engine and by kind of news (earnings beat, forecast cut, buyout...), at +5 min / +1 hour / +1 trading day, for every signal (traded or not). Greyed-out rows have fewer than 10 signals, too few to tell yet. The **Speed** card shows how fast news turns into orders and which sources are slowest. |
| **Backtest** | **Local ML model**: train or retrain the price model and see how it did on news it never saw, and **Shared training** (the student model that learns from Pro AI's labels, see [Shared training](#shared-training)). **Backtests**: run the AI over historical Benzinga news for a date range and see what it would have done. |
| **Settings** | Everything below, plus news sources (search, filter by region/kind, turn whole groups on/off, edit or add any YouTube `/live` link or RSS feed), API keys and the live-trading lock. |
| **Logs** | System status (GPU, Alpaca, AI engine, every stream/feed), **Run diagnostics**, the full log, and **Rejected AI responses** (anything that failed validation). |

### How fast is it?

From the moment NewsTrader sees a story to the moment the order is placed usually takes a few seconds. Most of the
delay happens before that, while the news is on its way to NewsTrader:

| Step | Typical time | What it is |
|---|---|---|
| Website delay | seconds to minutes | How late the website or feed itself is: the time between when a story says it was published and when it shows up in the feed. NewsTrader can't change this. Google News feeds are a few minutes behind. |
| Checking interval | up to 15 s / 30 s / 5 min | How often each feed is checked: every 15 seconds for breaking-news wires (PR Newswire, GlobeNewswire, SEC 8-K filings, Federal Reserve press releases, Trump's Truth Social posts), every 30 seconds for other feeds, every 5 minutes for Google News. Alpaca/Benzinga news is pushed instantly. Each check only asks "anything new?", and a website that asks NewsTrader to slow down is left alone for as long as it asks. |
| TV | about 10-20 s | The audio is cut into 10-second clips and turned into text. After a company is mentioned, NewsTrader waits 4 seconds so the sentence can finish, then the AI reads it. |
| Thinking time | under 1 s (local) / a few s (Claude) | The AI engine reading the story. |
| Chart check | usually under 1 s | Reading the stock's chart (see [Charts](#charts-patterns-and-indicators)). A signal never waits more than 8 s for it, a sell of a stock you hold doesn't wait for it at all, and other trades and the kill switch never wait behind it. |
| Order | about 1-2 s | The risk checks, a fresh look at your account and the price, and sending the order to Alpaca. |

**Where to see it:** each row in **Signals** and **Trade Log** has a small line such as *"2.1 s from seeing the news
to the order (the news was 38 s old when it arrived)"*. Hover over it for each step. **Performance → Speed** shows the
typical (median) times over the last 30 days, the typical delay of every source and the three slowest ones, so you
can turn off sources that are always late. There, *feed delay* is how old a story already was when NewsTrader first
read it: mostly the website's own delay, plus at most one checking interval. For TV, "published" means when the
words were spoken, so its delay is the clip, the transcription and the 4-second pause.

---

## The AI engine: local machine learning or Claude

Pick it in **Settings → AI engine**. The default is **Local machine learning**.

### Local machine learning (free, default)
It runs on your computer, needs no API key, and keeps working offline after the first download. For every company named in a story:

1. It picks out the **headline plus the sentences about that company**. In "Apple sues Samsung", Apple and Samsung each get their own read.
2. **News-event rules** look for the kind of news that actually moves stocks: earnings beats and misses (including the numbers, e.g. "EPS $1.20 vs $1.35 est"), raised or cut forecasts, buyouts, analyst up/downgrades and price targets, FDA decisions and trial results, share offerings, buybacks, dividend changes, index changes, lawsuits and fines, recalls, hacks, strikes, contract wins, bankruptcy risk and more (about 70 kinds). They also work out **who** the news is for:
   - the company being bought goes up, the buyer is neutral
   - the analyst firm is neutral, the stock it rated gets the call
   - the winner of a contract goes up, the company it replaced goes down; a company only named in passing gets nothing
   - a forecast cut beats an earnings beat in the same headline ("beats estimates but cuts outlook" is bearish)
   - "denies", "no plans to", "fails to" turn the event around; "reportedly" / "sources say" lowers confidence
   - stories about a move that already happened ("Why Nvidia stock jumped"), opinion pieces, round-ups of many stocks and law-firm adverts come out neutral
3. **FinBERT** scores the wording, for example "92% positive / 3% negative / 5% neutral".
   - With a recognised event, the event sets the direction, and FinBERT agreeing or disagreeing moves the confidence up or down a little.
   - With **no** recognised event, the wording alone decides, but those signals are always sent to **manual review**, never auto-bought.
   - Confidence is a bit lower when the company is only mentioned in the article, not the headline.
4. If you've trained the **price model** (below), it takes over the decision for written news (it also learns from the event the rules found). If the model and the event point opposite ways, the signal goes to manual review. It answers: "after headlines like this, how often did the stock beat the S&P 500 over the next hour?" Confidence is then that tested probability. TV transcripts are always scored on wording only, because the price model learned from written articles.
5. Without a price model in use, a **student model** (if you've trained one, see [Shared training](#shared-training)) reads the written stories that have no recognised event instead of FinBERT. Those signals still always go to manual review.

What it can't do (Claude can):
- understand context, such as whether news was already expected, or who is speaking
- handle US macro news that names no company ("Fed cuts rates"). The local engine skips those stories. International macro news ("Bank of Japan raises rates") can give a signal for that country's US-listed fund (EWJ, FXI, EWG…), always for manual review.
- read news that isn't in English. Non-English text feeds are skipped by the local engine (TV is translated, so that works). Claude reads any language.

How good is it? On 150 labelled headlines written by people who never saw the rules, the right call (good / bad / neutral for each company) was 66% at the first look, vs 45% for v0.2. Those misses were then used to fix general gaps (it's about 92% on that set now, but that number is flattering because the set was used for the fixes). In those tests the engine never auto-traded the wrong way; unclear cases go to manual review. You can run the tests yourself: `python scripts/eval_detection.py --compare`.

### Training the price model (recommended)
Go to **Backtest → Local ML model → Train the price model**. It's free and runs in the background while trading continues.

1. It downloads about 6 months of Benzinga articles plus minute-by-minute prices from Alpaca, using your paper keys.
   - It takes a short sample from every hour of every trading day, and uses the same text the live feed sees.
   - The first time takes 5–20 minutes; later trainings only download the new days.
2. For each headline it measures what the stock did from 1 minute after the news to 1 hour later, minus what the S&P 500 did.
3. It learns from the older 80% of headlines, using only the ones where the stock clearly reacted (moved 0.3%+ vs the market).
4. Then it **tests itself on the newest 20%, which it never saw**. That test uses *every* headline, including ones where the stock barely moved, because live trading can't know that in advance.
5. The card shows:
   - how often it picked the right direction on that unseen news, next to the score you'd get by always guessing the same thing
   - its "edge over chance" (AUC, where 0.5 is a coin flip) with a likely range
   - a table of what each confidence threshold would have done, including what plain buying on bullish calls earned

The price model is **only used if it passed that test**. Its edge over chance has to hold up when the test days are reshuffled (so it isn't luck), over at least 10 trading days. Honestly, predicting the next hour from headlines is hard, so don't be surprised if it doesn't pass. The usual fix is more history (Settings → AI engine → Training history).

**If it doesn't pass:** the engine keeps scoring with FinBERT alone. Those signals then go to **manual review instead of auto-buying**, because your own history just showed the wording didn't reliably predict moves. You can change this with Settings → AI engine → *Sentiment-only signals can auto-buy*. While LIVE (real-money) trading is on, sentiment-only signals always need your approval.

> **Confidence with the price model is lower — that's normal.** It's an honest, tested probability, so 60–70 is already a strong call. Use the threshold table on the Backtest tab to pick your **buy** and **review** thresholds in Settings → Trading. With FinBERT alone, the default 80/60 thresholds make sense.

Retrain every month or so, so the model learns from recent news.

### Claude (optional, paid)
Claude reads each story, argues the bull case and the bear case, then gives a direction and a 0–100 confidence. It understands context much better, but every analysed story costs money (see [costs](#what-it-costs)) and it needs an Anthropic key. A daily spend cap is a hard stop.

You can backtest either engine on the Backtest tab. With the local engine, only test dates **after** the price model's training range. It has already seen the news inside that range, and the app warns you if the dates overlap.

---

## Pro AI (for strong PCs)

Pro AI is a second, bigger AI that runs **on your own graphics card** - free, and offline after a one-time download. It doesn't replace the main engine. It reads the stories the main engine finds hard:

- **live TV** transcripts (people talk in half-sentences, and the main engine only reads the wording)
- **market-wide news** that names no company ("Fed cuts rates", "new tariffs on chips"). Pro AI can answer with index, sector or country funds (SPY, QQQ, XLF, SMH, EWJ, FXI…) from a fixed list.
- news that **isn't in English** (it reads any language)
- stories where the local engine **only saw the wording** (no news event recognised), or **saw nothing** although a company was named

**It starts as watch-only.** In *Watch only* mode (the default) Pro AI writes down what it would have done, and that's all: its calls show up in the Signals tab with a purple **Pro AI - watching** badge, and they are **never traded, never alerted and never merged** with the main engine's signals. They *are* price-checked like every other signal, so after a week or two **Performance → By AI engine** shows whether Pro AI is right more often than the main engine on your own news. Signals the main engine made also show what Pro AI thought ("Pro AI agrees" / "Pro AI: bearish").

Once the scoreboard says it's good, you can switch it to **Judge hard cases**. Then, on hard stories only:
- if Pro AI disagrees with a main-engine signal, that signal goes to **manual review** instead of being traded (the trade waits a few seconds for Pro AI's answer, at most the "skip a story after" time; if Pro AI is too slow, the main engine's call stands). A signal Pro AI held back is only traded when you approve it - later reports of the same news don't trade it either.
- only signals that would be traded automatically wait for Pro AI. Signals below the buy threshold go to manual review as usual, and **selling a stock you hold is never held back or delayed**. Other stories are analysed while a signal waits.
- if Pro AI finds a stock the main engine missed, it raises a **new manual-review signal** for you to approve or dismiss

In this version **Pro AI never places a trade by itself**, in either mode. Paper trading and the live-trading lock work exactly as before.

**Which model for which computer?** "Auto" picks the biggest model that fits your graphics memory next to everything else (the desktop, other apps, and TV transcription, which needs about 5 GB on an NVIDIA card).

| Your computer | Model Auto picks | Download | Graphics memory it needs |
|---|---|---|---|
| NVIDIA 8 GB (e.g. RTX 4060, 3060 Ti) with TV transcription off | Qwen3.5 4B | 2.7 GB | 4.2 GB |
| NVIDIA 12–16 GB with TV on (e.g. **RTX 5070 Ti**, 4070 Ti Super, 4080) | **Qwen3.5 9B** | **~5.7 GB** | 7.4 GB |
| NVIDIA 16 GB with TV transcription off | Qwen3.5 9B (higher quality) | 7.5 GB | 9.2 GB |
| NVIDIA 24 GB (e.g. RTX 3090, 4090) | Gemma 4 26B-A4B | 14.2 GB | 16.8 GB |
| NVIDIA 32 GB (e.g. RTX 5090), Mac with 48 GB+ | Qwen3.6 35B-A3B | 22.1 GB | 24.8 GB |
| Mac (Apple Silicon) with 16 GB | Qwen3.5 9B | 5.7 GB | (shared memory) |

With TV transcription on, an 8 GB card has no room left for Pro AI. You can also pick a model yourself (the list says whether each one fits this PC). Gemma 4 12B and Qwen3.8 27B are never picked automatically (the 27B is the most careful but about twice as slow). Qwen3.5 0.8B is only for checking that Pro AI runs - it is too small to judge news. Macs need Apple Silicon (M1 or newer); Intel Macs can't run Pro AI. Computers without an NVIDIA card can use the slower "any graphics card" (Vulkan) version or the processor, but you have to choose the model yourself.

Besides the model, the app downloads the llama.cpp server that runs it: about 580–660 MB for NVIDIA cards on Windows (it includes NVIDIA's runtime), 33 MB for the "any graphics card" version, 12 MB on a Mac. For an RTX 5070 Ti that's about **6.3 GB in total**.

**Set it up:** Settings → **Pro AI (for strong PCs)** → **Set up Pro AI**. It shows your graphics card, how its memory is shared out, the recommended model with its download size, and your free disk space. Click **Download and set up**. A progress bar shows the download (it continues where it stopped if the internet drops). Every file is checked against a fixed size and fingerprint (SHA-256), so a broken or tampered download is thrown away. When it's done Pro AI turns on in Watch-only mode and starts by itself, and from then on every time you open NewsTrader. A small **Pro AI** light in the top bar shows it's running (green = watching, yellow = starting, red = a problem - click it).

**Test my PC** (on the same page) runs Pro AI on 20 test headlines with known answers and shows:
- **seconds per story** - under ~3 s is fast enough for live news
- **all on the graphics card** - "no" means part of the model runs on the processor, which is much slower; pick a smaller model
- **right x/20** - how often it read the news the way a trader would

Pro AI runs only on this computer (`127.0.0.1`, with a random password). If it crashes, it is restarted once; Logs → Run diagnostics checks its files, its server and whether the whole model is on the graphics card.

**Delete it:** Settings → Pro AI → **Delete downloads** removes the server and every model (and turns Pro AI off). You can set it up again any time. The files are in the `models/llm` folder (see [Where your files are](#where-your-files-are)).

---

## Shared training

Pro AI reads news better than the free local engine, but it needs a strong graphics card. Shared training lets people
who have one help everyone else - and nobody needs an AI service at trade time.

**1. Pro AI labels old news.** Settings → Pro AI → **Label old news** → **Start labelling**. Pro AI reads the old
Benzinga headlines that training the price model downloaded (so train the price model once first), and writes down for
each company whether the news was good, bad or neutral, and how sure it is.
- It runs in the background, one story at a time, so Pro AI's other slot stays free for live news, and live stories
  always go first.
- It pauses while the US stock market is open (from 9:20am ET until the 4:00pm close), so stock trading is never
  slowed. Crypto trades around the clock: live stories still go first, and the labelling's database work runs in
  the background, so crypto signals and the take-profit checks aren't held up.
  *Label old news while the market is open* in Settings → Pro AI changes that.
- Pause it any time. It carries on where it stopped, also after a restart. The box shows how many stories are done and
  roughly how much labelling time is left.

**2. A student model learns from the labels.** Backtest → Local ML model → Shared training → **Train with everyone's
labels**. A small, fast model learns from your labels and everyone's shared ones what Pro AI would say. It runs on any
computer (it reads a story in about a millisecond, no graphics card needed). It reads what the price model reads:
the headline and the sentences about the company, with the company's name replaced by a placeholder (and every other
company by another one, so it learns wording, not names), plus FinBERT's scores and what the news-event rules found.
- It's tested on the newest 20% of the labels (by date), which it never saw while learning. The card shows how often it
  agreed with Pro AI there, next to the score of always giving the most common answer, and how many of the "Test my PC"
  headlines (labelled by people) it gets right.
- A newly trained student is only used if it does at least as well as the one in use, on the test labels the one
  in use never learned from. (When it already learned from nearly all of them, the bar is the score it got on its
  own test when it was trained.)
- **How the engine uses it:** only for written stories where the news-event rules found no concrete event - the ones
  the engine used to judge by FinBERT's reading of the wording alone. There, the student's reading replaces FinBERT's
  direction, and those signals still **always go to manual review**, never auto-bought. When an event *is* recognised,
  the event still decides; if the student confidently reads it differently, the confidence goes down a little (8
  points, or 4 if it reads the story as neutral). It never raises a confidence. TV transcripts, crypto and country
  funds don't use it, and nothing changes until a student is trained (Settings → AI engine → *Use the student model*
  turns it off).
- Whether the student reads news better than FinBERT alone hasn't been measured yet - that needs real shared labels.
  Check it with `python scripts/eval_detection.py --sentiment finbert --compare --student data/models/student` and in
  Performance → By AI engine before you trust it.

**3. Sharing your labels.** Backtest → Local ML model → **Share my labels** saves your labels in one file in your
Downloads folder (`newstrader-labels-<date>-<code>.jsonl.gz`), shows it and opens GitHub's upload page. Then:
1. Sign in (a free GitHub account is enough) and drag the file onto the page.
2. Click **Propose changes** (it may say **Commit changes**).
3. Click **Create pull request**.

The file holds only the news id, a fingerprint of the headline, the ticker, Pro AI's direction and confidence, the
kind of event, the Pro AI model and the date: **no headline text, no keys, no trades**. `<code>` is a random code made
once on your PC; it isn't linked to you. The owner reviews every upload, and an automatic check turns down broken files
(see [shared/labels/README.md](shared/labels/README.md)).

**4. Everyone's labels** are downloaded once a day (and with **Get everyone's labels now**) from the `shared/labels`
folder of this repo. Only new files come down, and each one has to match GitHub's fingerprint for it and pass the same
checks as the automatic check before it's used. Labels are matched with the headlines *you* downloaded, by news id and
the headline fingerprint, so the more history you've trained the price model on, the more labels you can use. Turn the
daily check off in Settings → AI engine → *Get everyone's labels once a day*.

---

## Charts: patterns and indicators

NewsTrader reads each stock's price chart the way a day trader would - with fixed rules, no AI and no extra cost. It
looks at:

- **1-minute bars** for the last two trading days (the live price, VWAP, gaps, the day's highs and lows), **5-minute
  bars** built from them (most patterns - single 1-minute candles are mostly noise), and **daily bars** for about a year
  (the bigger trend, the 50- and 200-day averages, how much the stock normally moves in a day).
- **Indicators:** RSI, MACD, VWAP, moving averages, Bollinger Bands, ATR (a normal day's move) and relative volume
  (trading compared with normal for that time of day).
- **Patterns:** candlesticks (hammer, engulfing, morning/evening star, three soldiers/crows...), indicator events (RSI
  overbought/oversold and divergence, MACD crosses, back above / fell below VWAP, golden/death cross, squeeze
  breakouts) and chart structure (breakouts and breakdowns through support/resistance, opening-range breakouts, gaps,
  new highs/lows of the day, double tops/bottoms, bull/bear flags, volume climaxes).

It does two jobs, both careful by default.

**1. A second opinion on news signals** (Settings → Charts → *Check news signals against the chart*, default **Soft**).
Just before a news signal would be traded, NewsTrader reads that stock's chart:

| What the chart says | What happens |
|---|---|
| **Stretched**: RSI over 80, or the price 2+ normal days' moves away from VWAP | The signal goes to **manual review** instead of being traded - the move may already be over (like "don't chase"). |
| **Disagrees** | Soft: the confidence goes down 5–15 points (so it may need your review). Strict: manual review. |
| **Agrees** | The confidence goes up 2–10 points - but **never** enough to turn a manual review into an automatic trade. |
| **Mixed**, or no up-to-date chart | Nothing changes. |

Selling a stock you hold is **never held back** by the chart, and approving a signal by hand skips the check. If the
chart can't be read in 8 seconds, the signal carries on as if the check were off.

**2. Signals from the chart alone** (Settings → Charts → *Signals from the chart alone*, default **Watch only**). About
once a minute while the market is open, NewsTrader reads the chart of every stock the market monitor watches. A chart
signal needs a fresh trigger (a breakout, a flag, a double bottom, a VWAP reclaim...), heavy volume (1.5x normal or
more) and at least one more thing agreeing (the trend, the side of VWAP, momentum, a candle). Never a lone
candlestick, never a price that's already stretched, confidence at most 75, and at most one per stock and direction
every 30 minutes.

**Chart signals start as watch-only.** They show in the Signals tab with a teal **Chart - watching** label (filter:
*Only chart signals* - the list hides watch-only signals at first), and they are **never traded and never alerted**. They are price-checked like every other
signal, so after a week or two **Performance → By AI engine** ("Chart patterns") and **By news type** ("Chart:
Breakout", "Chart: Bull flag"...) show whether they actually work. If they do, switch to **Manual review**: each new
chart signal then asks you to approve or dismiss it. **In this version chart signals never place a trade by
themselves.**

**See a chart:** on the Market tab, click any stock (the watched list, top movers, spikes or the market gauges). The
chart card shows today's price with VWAP (dashed) and the nearest support and resistance, labels for the indicators,
every pattern showing right now with a plain explanation, and a one-line summary such as *"Uptrend, above VWAP,
breaking out on heavy volume"*. On the Signals tab, open a signal and click **Show the chart**.

**Reading the labels** (hover over any label in the app for the same explanation):

| Label | What it means |
|---|---|
| RSI 63 | How fast the price has been moving (0–100, 5-minute chart). Over 70 = it ran up fast, under 30 = it fell fast. Over 80 (or under 20) = stretched. |
| MACD: momentum up / down | Whether the move is speeding up or slowing down. |
| +0.8% vs VWAP | Above or below the average price everyone paid today. Above = buyers in control today; far above = stretched. |
| Volume 2.1x normal | Trading compared with normal for this time of day. 1.5x or more = heavy, which makes a move more believable. |
| Uptrend / Daily: uptrend | The trend on the 5-minute chart and on the daily chart. |
| Normal day's move 2.3% | ATR: how much the stock usually moves in a day. |
| Leans bullish / Leans bearish / Mixed | Everything above added up (a score from -1 to +1). |
| On a signal: **Chart agrees +4**, **Chart disagrees -10**, **Stretched: RSI 84**, **Chart mixed**, **No chart** | What the chart check said, and how many confidence points it added or took off. The confidence shown on the signal is the news engine's own; the label shows the change. |

**Data and limits:** prices come from your Alpaca account (or the simulator's free prices), the same feed as the
Market tab. Stocks the market monitor already watches cost no extra requests (the chart reuses its minute-by-minute
prices); any other stock needs two, and daily bars are downloaded once a day. Charts stay under 60 requests a minute
(the free plan allows 200 for the whole app). On the free **IEX** feed volume is only part of all trading: "x normal"
compares IEX with IEX, so it's still a fair guide, but quiet stocks can go minutes without a trade (with no trade in
30 minutes the chart check is skipped). Charts show what the price has done, not what it will do.

---

## Crypto (paper)

NewsTrader can also trade crypto - Bitcoin (BTC/USD), Ether (ETH/USD) and Solana (SOL/USD) to start with - on your
Alpaca **paper** account. It's **off by default**: turn it on in **Settings -> Crypto**.

> ⚠️ **Crypto moves fast and trades all night; the take-profit only works while NewsTrader is open, the safety stop is
> kept at Alpaca.**

**What's different from stocks**
- Crypto trades **24 hours a day, 7 days a week**, so the market-hours check doesn't apply to it.
- It's bought by **dollar amount** (Settings -> Crypto -> *Max $ per crypto trade*, default $500), so you get a fraction
  of a coin. It's paid from cash: crypto can't be bought on margin.
- It's **never shorted**. Bearish news about a coin you don't hold is ignored (the Signals tab says why); bearish news
  about a coin you hold sells it.
- NewsTrader doesn't add to a coin you already hold.
- **Paper only**: while LIVE trading is on, NewsTrader doesn't buy crypto.
- It needs an Alpaca account: the built-in simulator can't trade crypto (Settings -> Crypto says so).

**Stop-loss and take-profit.** Alpaca has no bracket orders for crypto, so NewsTrader does it in two parts:
1. **Safety stop (held at Alpaca).** As soon as a buy fills, NewsTrader places a stop order for the whole position,
   3% below the buy (Settings -> Crypto -> *Safety stop*). It sits at Alpaca, so it works **even while NewsTrader is
   closed**. It's a stop-limit order with its limit 0.5% lower; if the price crashes through it too fast for it to
   fill, NewsTrader sells at market when it sees that (while it's open).
2. **Take-profit (watched by NewsTrader).** About every 15 seconds, day and night, while NewsTrader is open, it checks
   the price. At the target (6% above the buy, *Take-profit*) it cancels the safety stop and sells the whole position.
   **While NewsTrader is closed, only the safety stop works.**

Every time NewsTrader starts, it checks each crypto position it opened: a missing safety stop is put back (before
the take-profit is tried), and the plans for coins that were sold (by the stop, by you, or by the kill switch) are
tidied away. Crypto bought outside NewsTrader is left alone. Selling on bearish news, or with **Close** on the
Portfolio tab, cancels the safety stop first; if the sale fails, the safety stop goes straight back in.

**Which news trades crypto.** The pre-filter finds the coins in your list by name ("bitcoin", "ether", "ethereum",
"solana"), by cashtag ("$BTC"), and by Alpaca's news tags ("BTCUSD"). Short forms such as "sol" or "eth" only count
in a story about crypto. The local engine has a small, careful set of crypto rules:

| News | Direction |
|---|---|
| A spot ETF approved / rejected or delayed | up / down |
| Big ETF inflows / outflows | up / down |
| An exchange hacked or exploited | down |
| A regulator suing / dropping a case or approving | down / up |
| A country banning it / lifting a ban | down / up |
| A big exchange listing / delisting it | up / down |
| A company buying it for its treasury (or a government reserve) | up |

Anything else about a coin is judged on its wording only, so it goes to **manual review**, never an automatic trade. A
company's own news that only mentions a coin ("a bitcoin miner mined 700 bitcoin") never trades the coin. The trained
price model learned from stocks, so it's never used for crypto. With *Trade crypto on news automatically* off, every
crypto news signal waits for your approval. Pro AI only reads stocks.

**Shared limits.** The kill switch, the daily loss limit, max open positions, the cooldown per ticker and *Max % of
account in one stock* apply to crypto too. The blacklist / whitelist and the minimum share price are for stocks only
(crypto has its own list).

**Charts and the Market tab.** Click a coin on the Market tab's **Crypto** card (its price and change over 24 hours)
for its chart: the last 24 hours, with VWAP averaged over 24 hours and days that start at midnight UTC. The market
monitor checks the coins for sudden spikes around the clock, chart signals for them run 24/7 (watch-only, as for
stocks), and the scoreboard checks crypto calls after 5 minutes, 1 hour and 24 hours.

**The kill switch** cancels the safety stops like every other order, and NewsTrader stops watching the take-profits.
When you re-arm trading, the safety stops go back in.

---

## Solana memecoins (paper)

> ⚠️ **PAPER ONLY - pretend SOL, never a real trade.** The desk has no wallet and no keys, and it can't send anything
> to the Solana network: it only reads public data and writes pretend trades into NewsTrader's database.
> - **Real memecoins are mostly rugs.** Most brand-new coins lose nearly everything within hours, and their makers
>   often sell on everyone else. Passing all 7 gates doesn't make a coin safe.
> - **Paper fills are kinder than real ones.** Real trades face bots that buy first, transactions that fail and
>   priority fees. Here a buy just takes Jupiter's quote minus a 1% haircut and a 0.0005 SOL fee.
> - **Nobody knows whether it works.** NewsTrader never claims it makes money. The reject audit (below) measures it.

It's **off by default**: turn it on in **Settings -> Solana (paper)**. While it's off it makes no internet calls.

**What it does, step by step**
1. **The feed.** About once a minute it reads the newest Solana pools on GeckoTerminal. So many coins launch every
   minute that this list only covers the last minute or so, so young pools go on a watchlist and are looked at again
   (30 at a time) when they're old enough: every 3 minutes while they're busy, less often while they're quiet, never
   after 2 hours.
2. **The trigger** picks a pool that is 3-120 minutes old, has $8,000+ in it, 10+ buys from 8+ different buyers in
   the last 5 minutes with at least 1.5 buys per sell, a price up 5-40% in those 5 minutes, and a fully diluted value of
   $20k-$5M. That's a **momentum guess**, nothing more. Each pool is picked once, each coin at most once a day; at most
   20 wait, and one that waited over 10 minutes is skipped.
3. **The 7-gate pre-flight checklist** (below). One failed gate stops the coin.
4. **A paper buy** of 0.1 SOL (0.05 SOL when nobody knows who made the coin) when every gate passed.
5. **Exits**, checked every 15 seconds with a Jupiter quote to sell the whole position: a **stop-loss** (-8% against
   the SOL paid), a **trailing stop** (10% below the best value, once it was up 15%) and a **time stop** (4 hours). A
   sale fills at the quote minus the haircut and the fee, and P/L counts every fee and haircut. If Jupiter finds no way
   to sell, the value becomes an **estimate** (the price feed x your coins x 0.95) and nothing is sold until a real
   quote comes back. After 3 "no way to sell" answers in a row the position is marked **CAN'T SELL** in red and you get
   an error alert - with real money you'd be stuck.

**The 7 gates.** No scores: a coin must pass all of them, and a pass never outvotes a fail. Anything that couldn't be
checked - a source that didn't answer, a timeout, a missing or unknown field - is a **fail**, except where it says
otherwise.

| # | Gate | Passes when |
|---|---|---|
| 1 | Authority | Nobody can make more of the coin or freeze your coins. Checked on the Solana network and in RugCheck's report (and Jupiter's audit when Jupiter lists it). If they disagree, it fails. |
| 2 | Sell check | The coin has no trick features (Token-2022 extensions other than a short harmless list - e.g. a transfer hook, a pause switch, a permanent delegate or frozen new accounts all fail), any transfer fee is at most 10% **and** can't be changed (a changeable fee fails even at 0%), and a real Jupiter round trip - buy the order size, then sell ALL of it back - works and loses under 10%. |
| 3 | Liquidity | The pool's liquidity is burned or locked (99%+; pump.fun's bonding curve counts as locked), any time lock opens 30+ days from now (an unknown date fails), the pool, fetched again right now, holds $8,000+, and your buy is at most 2% of it. |
| 4 | Holders | Leaving out pools, lockers and burned coins, the top 10 real holders own under 30% and nobody owns over 10%. Several accounts of one wallet count as one, all insiders RugCheck flags count as ONE holder, and any insider network fails. With your own RPC its holder list is checked too. |
| 5 | Creator | The creator isn't known for rugs, RugCheck doesn't call the coin rugged, and the creator didn't launch 3+ coins in the last 24 hours (this one counts; unknown dates count as recent). **An unknown creator, or one with no history, passes at half size.** |
| 6 | Chase + impact | A final Jupiter buy quote, right before the paper buy: the price ran up at most 15% since the coin was spotted, and the buy alone moves the price at most 3%. |
| 7 | Freshness | At the moment of the paper buy, every piece of evidence is at most 10 seconds old and error-free. If that's the only problem and the run took under 25 seconds, the whole checklist runs once more. |

They're numbered for people, but run cheapest first - 1, 3, 4, 5, then 2, 6, 7 - so most coins are turned down
before Jupiter's tiny free allowance is used.

**Desk limits** (they stop new paper buys, but open positions keep being watched and sold on paper): the app's **kill
switch**, a **daily paper loss limit** (0.5 SOL, sold plus still open; until midnight UTC), at most **5 open
positions**, **one position per coin**, and the **paper SOL** left (the wallet starts with 10 SOL).

**The reject audit.** Every coin the checklist judged is looked up again 1 hour and 24 hours later:
- **Rejected then ran**: a gate stopped it and its price later doubled - that gate may be too strict (or it was luck).
- **Passed then rugged**: it passed every gate, then lost 80% of its price or its pool, or RugCheck marked it rugged -
  the gates missed something.
- For each gate: how many coins it stopped and how many of those ran anyway.

**The Solana (paper) tab** shows a PAPER badge and the warning above, the paper wallet (SOL, and about how much in
dollars), the live checklist feed (7 lights per coin: green passed, red failed, grey not checked - hover for the
reason, click a coin for every gate's reason), open positions with live P/L and their exit levels, closed trades, the
reject audit, and **Pause / Resume**, **Check the feed now** and **Reset paper wallet** (you type `RESET`; open
positions are taken off the books and older trades show as "old wallet"). A small **Solana** light in the header shows
the desk while it's on (red when a position can't be sold). Alerts reuse the usual types: a paper buy is "trade
placed", a paper sale "trade filled", the daily paper loss limit "daily loss limit hit", and "can't sell" an error.

**Where the data comes from** (all free and read-only; nothing is ever signed or sent):

| Source | What for | Limit the desk keeps to |
|---|---|---|
| GeckoTerminal | new pools, pools again (Gate 3), follow-ups | under 25 calls a minute (about 30 for everyone) |
| Solana network (the free public RPC, or your own) | the coin's mint account (Gates 1, 2) | one call every 0.5 s |
| Jupiter (price quotes, prices, token info) | Gates 1, 2, 6 and the exits | one call every 1.5 s, and after "too many requests" none until Jupiter says |
| RugCheck | the risk report (Gates 1-5), "rugged" in the follow-ups | one call a second |

Your own RPC address (Settings -> Solana (paper)) is optional; only its host is ever shown or logged. The public RPC
won't list a coin's biggest holders, so the holder list comes from RugCheck - with your own RPC it's checked there
too. pump.fun's own website blocks apps, so it isn't used. **Logs -> Run diagnostics** checks each source while the
desk is on.

**Why there is no real-money mode.** A real memecoin trade needs a wallet on this computer, its keys, and code that
signs and sends transactions. One bug, or one piece of malware, and the wallet is empty - and the coins themselves are
mostly built to take your money. NewsTrader has none of that on purpose: there is no code to hold keys or send a
transaction, and a test fails the build if anything like it appears (or a Solana signing library is added). Treat the
paper results as a best case: the real thing would do worse.

---

## The built-in simulator (no Alpaca account needed)

No Alpaca account? NewsTrader can still trade - with fake money, at real prices, without signing up anywhere. The
header then says **SIMULATED** (instead of PAPER).

**Where trades go** (Settings → Trading):

| Choice | What it does |
|---|---|
| **Automatic** (default) | Your Alpaca paper account when its keys are set, otherwise the built-in simulator. |
| Alpaca paper account | Always Alpaca. Without its keys nothing is traded (as before). |
| Built-in simulator | Always the simulator, even if you have Alpaca keys. |

If you already used NewsTrader with Alpaca keys, nothing changes: Automatic picks your Alpaca paper account, exactly as
before. **Real-money (live) trading always uses Alpaca**, whatever is picked here, and stays behind its lock.

**How the simulator works**
- It starts with **$100,000** of fake money (*Simulator starting cash*).
- Prices come from **Yahoo Finance's free data**, the list of US stocks from **Nasdaq's free symbol files**, and the
  market hours and holidays from a built-in New York Stock Exchange calendar.
- A buy fills at the latest price plus a little **slippage** (*Simulator slippage*, 0.05%: like a real order, it costs a
  bit more than the last price). An order sent while the market is closed fills at the next open.
- Every buy gets a stop-loss and a take-profit, checked against each minute's prices. If one minute touched both, the
  stop-loss counts first (the careful guess).
- The account is saved, so it survives restarts. **Reset simulator** (Settings → Trading, you type `RESET` to
  confirm) starts over with fresh fake money. Old simulated trades stay in the Trade Log, marked "simulated (reset
  ...)", so their profit and loss never mixes with the new account's.

**What needs an Alpaca account** (free at app.alpaca.markets) - the simulator can't do these:
- the real-time **Benzinga news feed** (Alpaca news). Every other news source and live TV still work.
- **downloading news history**, so **training the price model**, **backtests** and Pro AI's *Label old news* (it labels
  the history the price model downloaded)
- **crypto**

Everything else works the same: the news sources, TV, the AI engines, signals, charts, the market monitor (with
Yahoo's free top-movers lists), the Portfolio tab and the scoreboard. Yahoo's free data is unofficial: it can lag a
little, and sometimes pauses for a few minutes when it is busy. **Logs → Run diagnostics** checks it while trades go
to the simulator.

---

## Trading styles: Cautious, Normal, Aggressive

Settings → Trading → **Style** sets the important trading settings in one click. A table shows exactly what each style
sets (and what you have now) before you pick one:

| Setting | Cautious | Normal (the defaults) | Aggressive |
|---|---|---|---|
| Buy threshold | 88 | 80 | 72 |
| Manual review threshold | 70 | 60 | 55 |
| Stop-loss / take-profit | 1.5% / 3% | 2% / 4% | 3% / 6% |
| Max $ per trade | $500 | $1,000 | $2,000 |
| Max % of account in one stock | 5% | 10% | 15% |
| Max open positions | 3 | 5 | 8 |
| Daily loss limit | $200 | $500 | $1,000 |
| Cooldown per stock | 60 min | 30 min | 15 min |
| Chart check | Strict | Soft | Soft |
| Short selling | off | off | off |

- **Cautious**: fewer, smaller trades - only very sure signals are bought, with tighter stops. A good place to start.
- **Normal**: NewsTrader's standard settings.
- **Aggressive**: more trades, bigger positions and wider stops. That means **bigger swings up AND down - not more
  profit**.

Change any of those settings by hand and the style shows **Custom**. **Short selling stays off** in every style, and a
style **never touches live trading**.

---

## Why did it trade?

Click any signal (Signals tab, or **Why?** in the manual-review box) or any trade (Trade Log) for its card:

- **The news**: the headline (or what was said on TV), where it came from, when it was published and when NewsTrader
  saw it.
- **Which engine decided, and why**: the news event the rules recognised and what it usually means for the stock, the
  wording scores (e.g. 91% positive), the price model's probability, Pro AI's view (if it read the story) and what the
  chart said.
- **The decision, step by step**: the style and thresholds in use, the confidence before and after each change (e.g.
  "From the AI engine: 84 → Chart agrees: +4 → 88"), and every check with ✓ (passed), ! (sent to manual review) or ✕
  (stopped it) - the thresholds, the risk checks, "fresh data", "don't chase", the chart check and the order. If you approved it
  later, the earlier decision is listed too.
- **The speed timer** (see [How fast is it?](#how-fast-is-it)).
- **A price chart** from 30 minutes before the news to 2 hours after, with the news, the entry, the stop-loss, the
  take-profit and the exit marked.
- **The result**: the trade's profit or loss, and how the stock moved after 5 minutes, 1 hour and 1 trading day
  compared with the S&P 500 (SPY) - "better than the market" means the call beat just holding the market.

The steps are saved with each signal at the moment it is decided, so the card shows what was true then, not today's
settings. Signals from before this version show what's available. The chart needs prices from your trading account
(the simulator's free 1-minute prices only go back about 30 days).

---

## Settings explained

All settings are saved to `config.json` and changed in the app (Settings tab). The defaults are listed here.

**Trading**
| Setting | Default | Meaning |
|---|---|---|
| Where trades go | Automatic | Automatic = your Alpaca paper account if its keys are set, otherwise the [built-in simulator](#the-built-in-simulator-no-alpaca-account-needed). Or always Alpaca / always the simulator. Live trading always uses Alpaca. |
| Simulator starting cash / slippage | $100,000 / 0.05% | Only for the built-in simulator. Starting cash is used when you reset it. |
| Style | Normal | Cautious / Normal / Aggressive set the settings in the [styles table](#trading-styles-cautious-normal-aggressive); Custom = you changed one. |
| Auto-trade | on | Off = still record and alert signals, but never place orders ("monitor only"). |
| Buy threshold | 80 | Bullish signals at/above this confidence are bought automatically. |
| Manual review threshold | 60 | Between this and the buy threshold you get a "manual review" alert instead. |
| Stop-loss / Take-profit | 2% / 4% | Every buy is a bracket order with these exits. |
| Sell on bearish | on | A strong bearish signal sells a position you already hold. |
| Allow short selling | off | Strong bearish signals open a short when you don't hold the stock. |
| Don't chase | 3% | If the price already moved this much in the signal's direction since the news came out, the signal goes to manual review instead of auto-trading. If the move can't be measured (no prices from before the news, or the lookup failed) it goes to manual review too. 0 = off. |
| Fresh data only: news | 30 min | News older than this goes to manual review instead of auto-trading (it's probably priced in). Unknown age counts as too old: a written story whose feed doesn't say when it was published goes to manual review (live TV counts from when the words arrived). 0 = off. |
| Fresh data only: price | 120 s | The price an order is sized on must be at most this old, or the signal goes to manual review. Quiet stocks on the free IEX feed can go a while without a trade, so raise this if too many signals stop here. 0 = off. |

**Risk controls**
| Setting | Default | Meaning |
|---|---|---|
| Max $ per trade | $1,000 | Position size cap (whole shares only). Crypto has its own (Settings -> Crypto). |
| Max % of account in one stock | 10% | Includes what you already hold. |
| Max open positions | 5 | No new stocks once this many are held/pending. |
| Daily loss limit | $500 | When today's loss hits this, trading stops until the next trading day (and you get an alert). |
| Cooldown per ticker | 30 min | Don't trade the same stock again within this window. |
| Market hours only | on | Only trade 9:30–4:00 ET. If off, orders sent while the market is closed are queued by Alpaca for the next open. Alpaca doesn't allow bracket orders before/after hours. |
| Minimum share price | $1 | Skip penny stocks. |
| Blacklist / Whitelist | empty | Never trade / only trade these tickers (stocks only). |

**AI engine**
| Setting | Default | Meaning |
|---|---|---|
| AI engine | Local machine learning | Or Claude (paid). |
| Sentiment model | FinBERT | Or the built-in word list. It needs no download but is crude, and its confidence is capped at 79, so it never auto-buys on default settings. |
| Use the price-trained model | Auto | Auto = only if it passed its test. Always / Never are also available. |
| Sentiment-only signals can auto-buy | Auto | Yes, unless a trained price model failed its test (then manual review only). Or Yes always / No (review only). |
| Training history | 180 days | How much history the price model learns from. |
| Measure each stock's move over | 1 hour | 30 min / 1 hour / 2 hours. |
| Smallest move that counts | 0.3% | Moves smaller than this (vs the S&P 500) are left out of training. |
| Claude model / effort / daily spend cap | Sonnet 5.5 / low / $5 | Only when Claude is the engine. |
| Same-story / same-signal window | 15 min | The same headline from several outlets is analysed once. The same ticker + direction is one signal, traded once. |
| Max stocks per story | 3 | |
| Recognise news events | on | The event rules above. Off = the v0.2 behaviour (wording score only). |
| Country funds for world news | on | International macro news can create signals for country ETFs (always manual review). |
| Use the student model | on | Only does something once a student model is trained ([Shared training](#shared-training)): it replaces FinBERT's reading where no news event was recognised (manual review only) and can only lower an event's confidence. |
| Get everyone's labels once a day | on | Downloads new shared label files from GitHub, checked before they're kept. Nothing is uploaded. |

**Pro AI (for strong PCs)** - see [Pro AI](#pro-ai-for-strong-pcs)
| Setting | Default | Meaning |
|---|---|---|
| Use Pro AI | off | Turned on for you when you set it up. |
| What Pro AI may do | Watch only | Watch only = it records its calls, never trades or alerts. Judge hard cases = it can send signals to manual review (never trades by itself). |
| Model | Auto | The biggest model that fits your graphics card, or one you pick. |
| Stories it reads | Only the hard ones | Or every story that names a company. |
| Skip a story after | 20 s | When Pro AI is busy, newer stories go first and older ones are skipped. Also how long a signal waits for Pro AI in Judge mode. |
| Keep room for TV transcription | on | Leaves graphics memory free for live-TV speech-to-text when TV sources are on. |
| Server version | Auto | Matched to your graphics card and driver. |
| Label old news while the market is open | off | Off = [Label old news](#shared-training) pauses from just before 9:30am ET until the 4:00pm close, so it never slows trading. |

**Charts** - see [Charts](#charts-patterns-and-indicators)
| Setting | Default | Meaning |
|---|---|---|
| Check news signals against the chart | Soft | Soft = the chart nudges the confidence and a stretched move goes to manual review. Strict = a chart that disagrees also sends it to manual review. Off = no chart check. Sells of stocks you hold are never held back or delayed (they skip the chart check). |
| Signals from the chart alone | Watch only | Watch only = recorded and scored, never traded or alerted. Manual review = you approve or dismiss each one. Off = none. Never traded by themselves. |

**Transcription**
| Setting | Default | Meaning |
|---|---|---|
| Model | Windows: large-v3 on the NVIDIA GPU. Mac: large-v3-turbo, Auto | large-v3-turbo is ~4x faster with nearly the same accuracy. Intel Macs: try small or base. |
| Device | Windows: CUDA. Mac: Auto | Auto picks the NVIDIA GPU, the Apple GPU, or the CPU. |
| Max streams at once | 4 | The rest wait for a free slot. |
| Chunk length / context | 10 s / 60 s | How audio is cut, and how much recent transcript is analysed. |
| Wait for sentence to finish | 4 s | After a company is mentioned, wait this long before the AI reads the clip. Shorter = faster trades. |
| YouTube cookies from browser | none | Only needed if YouTube asks to "sign in to confirm you're not a bot". Chrome, Edge, Firefox, Brave or Safari. |

**News sources:** each source has a region, a kind (TV, news, social, live events), a language, a check interval (15 s for breaking-news wires, 30 s for other feeds, 5 min for Google News) and, for TV, a **Translate to English** switch. Live-event channels (White House, Fed…) only use one of the "max streams at once" slots while they're live, and take one from the lowest-priority always-on stream if needed.

**Market monitor**
| Setting | Default | Meaning |
|---|---|---|
| Market monitor | on | Scans every 60 seconds during market hours (pre/after-market scanning is optional, the data there is thin). |
| What to watch | positions, stocks with signals in the last 2 hours, your watchlist, today's top 20 movers | Up to 100 stocks. |
| Sudden spike | 3% within 5 minutes, on 3x normal volume | Stocks under $2 are skipped. |
| Market-wide move | 1% within 15 minutes, or each 1% step in the day's change | For the S&P 500, Nasdaq 100, Russell 2000 and Dow ETFs. |
| Look up the news behind a spike | on | Shows the latest Benzinga headlines for that stock. |
| Alert cooldown | 30 min per stock | Plus at most 3 spike alerts per scan. |

The free Alpaca data plan (IEX) sees part of the market's trading, so volume numbers are lower than the full market's. Spike detection compares a stock with its own normal volume, so it still works.

**Crypto** - see [Crypto](#crypto-paper)
| Setting | Default | Meaning |
|---|---|---|
| Trade crypto (paper) | off | Lets news about the coins below make signals and paper trades through Alpaca. |
| Coins | BTC/USD, ETH/USD, SOL/USD | Pairs priced in US dollars. Only ones Alpaca lists as tradable are used. |
| Max $ per crypto trade | $500 | Each buy's size in dollars (a fraction of a coin). |
| Safety stop | 3% | Below the buy, held at Alpaca (works while NewsTrader is closed). |
| Take-profit | 6% | Above the buy, watched by NewsTrader while it's open. |
| Trade crypto on news automatically | on | Off = crypto news signals wait for your approval. |

**Solana (paper)** - see [Solana memecoins (paper)](#solana-memecoins-paper). Pretend SOL only.
| Setting | Default | Meaning |
|---|---|---|
| Run the Solana paper desk | off | Off = no internet calls at all. |
| Paper buy size / wallet starts with | 0.1 SOL / 10 SOL | Half size when the creator is unknown. The starting SOL is used when you reset the paper wallet. |
| Max open paper positions | 5 | |
| Daily paper loss limit | 0.5 SOL | Sold plus still open, per UTC day. Then no new paper buys until midnight UTC. |
| Stop-loss / trailing stop / time stop | 8% / 10% below the best once up 15% / 4 hours | Checked every 15 seconds with a quote to sell it all. |
| Paper fill haircut / fee | 1% / 0.0005 SOL | Every paper buy and sale is this much worse than the quote. Real trades are usually worse still. |
| Check new pools every | 60 s | |
| Trigger | 3-120 min old, $8k+ in the pool, 10+ buys from 8+ buyers in 5 min, 1.5+ buys per sell, price +5% to +40% in 5 min, value $20k-$5M | A momentum guess - the reject audit measures it. |
| Gate limits | see the gates table | Round-trip loss 10%, transfer fee 10%, 99% liquidity locked, locks 30+ days, buy at most 2% of the pool, top 10 under 30%, one holder at most 10%, 3 launches in 24 h, chase 15%, price impact 3%, evidence 10 s. |
| Your own Solana RPC | empty | Optional, https only. Only its host is ever shown. |

**Display:** times in the app can follow this computer's time zone, New York (market) time, or UTC. **Check for updates** (on) looks at GitHub once a day and shows a banner when a newer NewsTrader is out. In the downloaded app (v0.4 and newer) the banner has an **Update now** button; nothing is installed until you click it.

**Alerts:** desktop pop-ups (Windows or Mac), Discord and phone alerts (ntfy, off until you set it up), each on/off.
You can also turn each alert type on/off (the
Solana paper desk uses the same switches for its paper buys, paper sales, daily paper loss limit and "can't sell"):
- trade placed
- trade filled/closed
- manual review
- errors
- daily loss limit hit
- spend cap hit
- kill switch
- sudden spike in a watched stock
- big move in the whole market

Use **Send a test alert** to check they work.

### Phone alerts (ntfy)

[ntfy](https://ntfy.sh) is a free app that shows notifications sent to a "topic" (like a private channel). No
account or sign-up is needed. NewsTrader can send every alert there too, with the same on/off switches as the other
alerts. Errors, the kill switch and the daily loss limit arrive as **high priority**.

1. **Settings → Alerts → Phone alerts (ntfy) → Create my topic.** NewsTrader makes a long random topic, like
   `newstrader-` followed by 24 random letters and numbers.
2. On your phone, install the free **ntfy** app (App Store or Google Play), tap **+** and paste the topic (the
   **Copy** button copies it). Tap **Subscribe**.
3. Back in NewsTrader, turn on **Phone alerts (ntfy)**, click **Save**, then **Send test alert**.

**Keep your topic private, like a password.** Anyone who knows it can read your alerts. That's why it's saved in your
`.env` file with your other keys (as `NTFY_TOPIC`), never in `config.json`, and the log only ever shows its last 4
characters. If you think someone knows it, click **Make a new topic** and subscribe to the new one.

If you run your own ntfy server, put its `https://` address in **ntfy server** (otherwise leave it as
`https://ntfy.sh`). Alerts are sent one at a time, a second apart, and if the server says "too many" NewsTrader waits
as long as it asks. A phone alert that can't be sent shows up as a warning in Logs; it never stops trading.
**Logs → Run diagnostics** checks the server when phone alerts are on.

---

## How a trade happens

```
News item ──► Stage 1: local pre-filter (free)
              Does it mention a listed company, $TICKER, "(NYSE: X)" or a known alias
              (e.g. "Jensen Huang" → NVDA)?                               no → ignored
          ──► Same story already seen from another outlet?               yes → counted, not re-analysed
          ──► Stage 2: AI engine
              Local ML: news-event rules + FinBERT read the sentences about each company
                        (+ the trained price model)
              Claude:   bull case → bear case → direction, confidence 0-100
          ──► Validation: real tradable US ticker, confidence 0-100, allowed values
              (anything else is rejected and listed in Logs → Rejected AI responses)
          ──► Same ticker + direction in the last 15 min? → merged into one signal
          ──► Chart check: agrees → a few points more confidence (never past the buy threshold
                               from below), disagrees → a few points less (strict: review)
          ──► Bullish ≥ buy threshold   → risk checks → news > 30 min old or price > 2 min old? → review
                                          → price already ran > 3% (or can't tell)? → review
                                          → chart says the move already happened? → review
                                          → bracket BUY (stop-loss + take-profit)
              between the thresholds    → "manual review" alert (Approve/Dismiss in Signals)
              Bearish ≥ buy threshold   → sell if you hold it (or short, if you turned that on)
```

Crypto (when it's on) follows the same path, but a buy is a dollar amount with a safety stop at Alpaca and a
take-profit NewsTrader watches (see [Crypto](#crypto-paper)), and bearish news never opens a short.

**Risk checks, in order** (any failure blocks the trade, and the reason is shown in Signals; crypto skips market
hours, the blacklist / whitelist, the minimum price and whole shares):
1. Kill switch
2. Auto-trade
3. Daily loss limit
4. Market hours
5. Blacklist/whitelist
6. Cooldown
7. Pending order already open for that stock
8. Max open positions
9. Max $ per trade
10. Max % per stock
11. Buying power
12. Minimum price
13. Whole shares

**Then two checks that send it to manual review instead** (approving it by hand skips both):
- **Fresh data only**: the news must be at most 30 minutes old and the price the order is sized on at most 2 minutes
  old.
- **Don't chase**: the price must not have already moved more than 3% toward the signal since the news.

Both **fail closed**: if NewsTrader can't tell how old the news or the price is (for example a feed that gives no
publish time), or the price lookup fails or times out, the signal goes to manual review. A missing answer is never
treated as a pass.

---

## Kill switch and live trading

**KILL SWITCH** (top right) immediately:
- stops all new trades, and
- cancels **every open order** on your Alpaca account.

You can also tick **"close every position"** in its confirmation box.

The Solana paper desk stops making new paper buys too; its open paper positions keep being watched and sold on paper.

Cancelling orders also removes the stop-loss/take-profit protecting your positions, so close them or watch them. That includes the safety stops of crypto positions (NewsTrader puts those back when you re-arm). Trading stays stopped, even after a restart, until you click **RE-ARM TRADING**.

**Live trading** (Settings → Live trading) needs all of these:
- live keys (`ALPACA_LIVE_API_KEY` / `ALPACA_LIVE_SECRET_KEY`)
- the confirmation box ticked
- the exact phrase `I UNDERSTAND THIS USES REAL MONEY`

When it's on, a red **LIVE · REAL MONEY** badge and banner show. It always resets to paper when the app restarts.

Our advice: stay on paper until the Performance tab shows the AI is reliably right over weeks.

---

## Make a real app (.exe / .app)

### Windows
After `run.bat` has worked once:
1. Double-click **`build_exe.bat`** (3–10 minutes).
2. Your app is in **`dist\NewsTrader\NewsTrader.exe`**. Keep the whole `dist\NewsTrader` folder together, because the exe needs the `_internal` folder next to it.
3. Right-click `NewsTrader.exe` → **Send to → Desktop (create shortcut)**.

The exe keeps its own settings, database and keys in `%LOCALAPPDATA%\NewsTrader`. Paste your keys again in Settings → API keys, or copy your `.env` file next to `NewsTrader.exe`.

The exe isn't code-signed, so SmartScreen may warn the first time: click **More info → Run anyway**.

### Mac
After `run.command` has worked once:
1. Double-click **`build_app.command`** (3–10 minutes).
2. Your app is **`dist/NewsTrader.app`**. Drag it into your **Applications** folder.
3. The first time you open it, macOS blocks it because it isn't from the App Store:
   - Click **Done**.
   - Open **System Settings → Privacy & Security**, scroll down, and click **Open Anyway**. The button shows for about an hour after you tried to open the app.
   - Enter your password.

   On macOS 15 and newer, right-click → Open no longer skips this.

The app keeps its settings, database and keys in `~/Library/Application Support/NewsTrader`. Paste your keys again in Settings → API keys.

---

## Updating
The app checks GitHub once a day and shows a banner at the top when a newer version is out (turn this off in Settings → Display). Nothing is downloaded or installed until you click something.

**Downloaded app, v0.4 and newer:** click **Update now** in the banner. NewsTrader:
- downloads the new version for your computer and checks it against the release's SHA-256 checksum (a damaged download is thrown away before anything changes),
- unpacks it next to the app and checks it's complete,
- closes the normal way (stopping trading and the Pro AI server), swaps in the new version and opens it. This takes about a minute.

It won't start while an order is being placed, and no trades are placed while it restarts. If a step fails, it puts the old version back, opens it and tells you why. Your settings, keys, history and the kill switch stay. If live trading was on, NewsTrader comes back in paper mode, like after any restart.

If the app is somewhere your account can't change (for example `C:\Program Files`, or a Mac app that isn't in Applications), or its Windows folder holds other files too, Update now saves the checked zip in your Downloads folder, shows it to you and says how to swap it in by hand. The banner's **Download** link always works for updating by hand.

**Downloaded app, v0.3:** its banner only has a Download link, so update by hand this once (see "Updating" in [RELEASES.md](RELEASES.md)). From v0.4 on, Update now does it for you.

From the source code: double-click **`update.bat`** (Windows) or **`update.command`** (Mac). It:
- pulls the latest code if you used GitHub Desktop / git (otherwise it tells you to re-download the ZIP), and
- updates all packages, including **yt-dlp**, which needs updating whenever YouTube changes something.

If you use the built app, run `build_exe.bat` / `build_app.command` again after updating.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `run.bat` says Python wasn't found | Reinstall Python 3.12 and tick **"Add python.exe to PATH"**. |
| `run.command` says Python wasn't found | Install Python 3.12 from python.org (Mac section, Step 1). |
| Mac: "can't be opened" / "unidentified developer" | System Settings → Privacy & Security → **Open Anyway** (see the Mac setup). |
| Mac: certificate / SSL errors | Run **Install Certificates.command** in `/Applications/Python 3.12`. |
| "FinBERT unavailable … using the built-in word list" | The one-time ~110 MB download from huggingface.co failed. Check your internet, then click **Retry FinBERT download** on the Backtest tab. |
| The price model "isn't used" | It didn't beat chance on unseen news. Train with more history (Settings → AI engine → Training history), or switch "Use the price-trained model" to Always at your own risk. |
| Training fails with Alpaca errors | You hit Alpaca's free rate limit or a network blip. Days already downloaded are saved, so click Train again later. |
| A TV stream says "offline - not live right now" | That channel isn't broadcasting. It re-checks every 5 minutes. Turn on another stream or add one. |
| YouTube error "Sign in to confirm you're not a bot" | Settings → Transcription → **YouTube cookies from browser** → pick the browser where you're logged in to YouTube. Then update (source version: run the update script; downloaded app: get the newest release). On a Mac, Chrome asks for Keychain access, and Safari needs Full Disk Access for NewsTrader/Terminal. |
| Streams fail after working before | YouTube changed and yt-dlp needs updating. Source version: run the **update** script. Downloaded app: click **Update now** in the banner (v0.4 and newer) or get the newest release from the Releases page. |
| "GPU unavailable … using CPU" (Windows) | No NVIDIA card? That's expected: it uses the CPU. Otherwise update the NVIDIA driver, restart, then run Logs → Run diagnostics. If it still fails, run `update.bat` (or get the newest release). |
| Mac: "Apple-GPU speech engine isn't installed" | Run `run.command` again (it needs macOS 14+ on an M-series Mac). |
| "Transcription falling behind" | Turn off a stream, or switch to `large-v3-turbo` (or `small` on an Intel Mac). |
| An RSS feed shows a red dot | That site blocked or changed its feed. Turn it off or remove it in Settings → News sources. |
| Headlines say "not in English - the local engine reads English only" | That feed is in another language. Turn it off, or switch Settings → AI engine to Claude. For TV, turn on **Translate to English** for that stream. |
| The Market tab is empty | It needs a trading account (your Alpaca keys, or the built-in simulator) and only scans during market hours (unless pre/after-market scanning is on). |
| No signals at all | Check Logs → System status. Is the ticker list loaded (needs Alpaca keys or the built-in simulator)? Is the AI engine OK? With Claude: is the key OK and the spend cap not reached? |
| "Simulator prices (free)" is red in diagnostics | Yahoo Finance's free data didn't answer. Check your internet; it usually comes back by itself within minutes. |
| Training or backtests say they need an Alpaca account | The built-in simulator has no news history. Add your Alpaca paper keys and pick Automatic or Alpaca in Settings → Trading. |
| Nothing trades | Signals → look at the **Outcome** column. The reason (market closed, cooldown, max positions, confidence below threshold…) is there. |
| Desktop pop-ups don't appear | Turn off "Do not disturb" / Focus. On a Mac, allow notifications for **Script Editor**. Use Settings → Alerts → Send a test alert. |

For anything else, look at **Logs**. Logs → Open log files shows the log folder (see [Where your files are](#where-your-files-are)).

---

## Truth Social and X (Twitter)

**Truth Social** has no official API. NewsTrader comes with Donald Trump's posts preloaded through the free public archive feed at trumpstruth.org. Free feeds can lag a bit behind the real posts. NewsTrader checks it every 15 seconds.

**Trump interviews and remarks** come in through:
- live TV: The White House channel (briefings and remarks, on by default), Fox News and Fox Business live events, Right Side Broadcasting (rallies and speeches), Forbes Breaking News, PBS NewsHour, C-SPAN. These are "live event" channels: they only use a transcription slot while they're live.
- news: a "Trump interviews" Google News feed (on by default) and White House announcements.

**X / Twitter** has no free, legal way to read posts automatically (the free API can only post). Your options:
1. **Buy X API access** (Basic tier, about $200/month). Paste the bearer token in Settings → API keys (`X_BEARER_TOKEN`). Then add an **X account (API)** source with the username. The adapter is already built in.
2. **Use an RSS service** such as rss.app (paid) that turns an X account into a feed. Add the feed URL as a **Social** source.
3. Self-hosted scrapers (Nitter/RSSHub) break often and are against X's terms, so they aren't included.

You can add more social accounts the same way (any RSS feed works as a "Social" source, with the poster's name as the speaker).

---

## What it costs
- **Alpaca paper trading, news and price history:** free.
- **Local ML engine (default):** free. It uses your computer's CPU, and needs one ~110 MB download.
- **Pro AI (optional):** free. It uses your graphics card, and needs a one-time download of about 3–23 GB depending on the model (about 6.3 GB for an RTX 5070 Ti).
- **Shared training:** free. Labelling uses Pro AI on your graphics card; sharing needs a free GitHub account.
- **Claude (optional):** each analysed story costs roughly **$0.002–$0.02** with Sonnet 5.5 at low effort, and about half that with Haiku 4.5.
  - Most news is filtered out for free before reaching Claude.
  - A busy day with all default sources is typically **$1–$5**.
  - The **daily spend cap ($5)** is a hard stop.
  - Claude backtests show a cost estimate first and stop at the budget you set. They don't count toward the live daily cap.

> **Backtest caveats:**
> - **Claude** was trained on data up to a cutoff date, so for older news it may already "know" what happened next.
> - The **local price model** has seen the news inside its training range.
>
> Treat backtests over those dates as optimistic.

---

## Where your files are

| What | Dev mode (`run.bat` / `run.command`) | Windows .exe | Mac .app |
|---|---|---|---|
| API keys | `.env` in the NewsTrader folder | `%LOCALAPPDATA%\NewsTrader\.env` (or `.env` next to the exe) | `~/Library/Application Support/NewsTrader/.env` |
| Settings | `data/config.json` | `%LOCALAPPDATA%\NewsTrader\config.json` | `~/Library/Application Support/NewsTrader/config.json` |
| Database (signals, trades, transcripts, training data, the simulator's account) | `data/newstrader.db` | `%LOCALAPPDATA%\NewsTrader\newstrader.db` | `…/NewsTrader/newstrader.db` |
| Logs | `data/logs/` | `%LOCALAPPDATA%\NewsTrader\logs\` | `…/NewsTrader/logs/` |
| CSV exports | `data/exports/` | `%LOCALAPPDATA%\NewsTrader\exports\` | `…/NewsTrader/exports/` |
| Models (Whisper ~3 GB, FinBERT ~110 MB, your price model) | `data/models/` | `%LOCALAPPDATA%\NewsTrader\models\` | `…/NewsTrader/models/` |
| Pro AI (its server and models) | `data/models/llm/` | `%LOCALAPPDATA%\NewsTrader\models\llm\` | `…/NewsTrader/models/llm/` |
| Shared training: your student model, everyone's label files | `data/models/student/`, `data/shared_labels/` | `%LOCALAPPDATA%\NewsTrader\models\student\`, `…\shared_labels\` | `…/NewsTrader/models/student/`, `…/NewsTrader/shared_labels/` |

On a Mac, Apple-GPU Whisper models are kept in the Hugging Face cache (`~/.cache/huggingface`).

`.env` and `data/` are never uploaded to GitHub (they're in `.gitignore`).

---

## For developers

- **Run tests:**
  - Windows: `.venv\Scripts\python -m pip install -r requirements-dev.txt`, then `.venv\Scripts\python -m pytest`
  - Mac: `.venv/bin/python -m pip install -r requirements-dev.txt`, then `.venv/bin/python -m pytest`

  GitHub Actions runs them on Windows, Linux and macOS for every push. It also runs a job that downloads the real FinBERT model, checks it on known headlines, and checks that the Apple-GPU Whisper repos exist (`scripts/check_models.py`).
- **Lint:** `ruff check .`
- **Detection scores:** `python scripts/eval_detection.py --set set2 --compare` (local engine). For Pro AI: `--engine pro --pro-url http://127.0.0.1:8080` (a llama-server you started) or `--engine pro --pro-model model.gguf --pro-server path/to/llama-server` (starts and stops its own). For a student model: `--sentiment finbert --student data/models/student`. The holdout set stays sealed either way.
- **Shared labels:** `python scripts/check_shared_labels.py [folder]` runs the checks every upload to `shared/labels` gets (`.github/workflows/check-shared-labels.yml`: read-only, no secrets, and both the workflow (`pull_request_target`) and the checker come from the target branch, never code from the upload, so an upload can't change its own check). A student model can ship with the app: put its `student.npz` and `student.json` in `newstrader/ml/student_model/` (used when none was trained on the PC; the app builds include that folder when it exists).
- **Modes:**
  - `run.bat --browser` / `./run.command --browser` opens the dashboard in your normal browser
  - `--headless` runs the server only
  - `NEWSTRADER_FAKE_BROKER=1` uses an offline fake Alpaca account for UI work (never places real orders)
- **App builds in CI:** Actions → **build-exe** (Windows) or **build-app-mac** (Apple Silicon) → Run workflow. Each one builds the app, then smoke-tests it: it starts, finds ffmpeg/yt-dlp/deno, and loads FinBERT.
- **Making a release:**
  1. Raise `__version__` in `newstrader/__init__.py` and add a `## vX.Y.Z` entry to `RELEASES.md`.
  2. Run Actions → **release** → Run workflow.

  A published version is never rebuilt, so to ship a fix (or a newer yt-dlp after a YouTube change), raise the version (e.g. 0.2.1 → 0.2.2) and add its entry.

  The workflow builds Windows, Apple Silicon and Intel Mac apps and smoke-tests each one. It attaches the zips and SHA-256 checksums to a draft release, then publishes it. The release notes come from `RELEASES.md` (`scripts/release_notes.py`).

**Layout**

```
newstrader/
  app.py              desktop window (pywebview) + local server (FastAPI/uvicorn) startup
  config.py keys.py   settings (config.json) and API keys (.env)
  db.py state.py      SQLite + kill switch / daily halt / paper-live state
  orchestrator.py     starts every service
  api/                REST + websocket endpoints (token-protected, 127.0.0.1 only)
  sources/            RSS, Alpaca news websocket, social RSS, X API, presets
  audio/              yt-dlp resolver, ffmpeg capture, chunker, Whisper (CUDA / Apple GPU / CPU), stream manager
  ai/                 ticker table, pre-filter, de-dupe, engine choice, Claude client, prompts, validator, pipeline
  ml/                 local engine: FinBERT sentiment, text targeting, price model, training data, trainer,
                      shared training (student model, label file format and checks, GitHub sharing)
  llm/                Pro AI: hardware check, pinned downloads, llama-server, engine, routing, service, Test my PC,
                      Label old news (the teacher for shared training)
  chart/              indicators, candlestick / chart patterns, chart reading, chart service (bar cache, chart
                      check on news signals, watch-only chart signals)
  market/             market monitor: spikes, market-wide moves, top movers
  trading/            Alpaca broker, the built-in simulator (sim_broker, free_data, nyse_calendar), live-trading
                      lock, risk checks, trader, trading styles (presets), decision trail, P/L, crypto symbols and the
                      crypto exit manager (safety stops at Alpaca, take-profits while the app runs)
  solana/             the Solana memecoin desk, PAPER ONLY: read-only data sources and their rate limits, parsers,
                      the 7 gates, the entry trigger, the checklist, the paper wallet and exits, the reject audit
  alerts/             desktop pop-ups (Windows / Mac), Discord, phone alerts (ntfy), alert manager
  performance/        price checkpoints, win-rate stats, speed timer, the "Why did it trade?" card
  backtest/           historical replay + bracket simulator
  web/                the dashboard (HTML/CSS/Alpine.js/Chart.js, no build step)
shared/labels/        shared training: label files people uploaded (checked on every upload)
tests/                pytest suite (risk rules, AI validation, ML engine, Mac support, pipeline, audio, alerts, backtest...)
```
Yes AI made it.
