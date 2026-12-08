"""One-click health check: tests every connection and tool and explains how to fix anything red."""

from __future__ import annotations

import asyncio
import logging
import platform
import sys
import tempfile

import httpx

from . import __version__, paths
from .alerts.ntfy import masked_topic
from .context import AppContext
from .tools import find_deno, find_ffmpeg, gpu_info, run_quiet

log = logging.getLogger(__name__)

MAC = sys.platform == "darwin"
UPDATE = "update.command" if MAC else "update.bat"


def _update_hint() -> str:
    """How to get newer bundled tools: the downloaded app can only be replaced by a newer release."""
    if paths.is_frozen():
        return "Get the newest NewsTrader release (Update now in the banner when one is out, or see RELEASES.md on GitHub)"
    return f"Run {UPDATE}"


def _check(name: str, status: str, detail: str, fix: str = "") -> dict:
    # status: ok | warn | error
    return {"name": name, "status": status, "detail": detail, "fix": fix}


async def _with_timeout(coro, seconds: float = 20):
    return await asyncio.wait_for(coro, timeout=seconds)


def _check_python() -> dict:
    v = sys.version_info
    text = f"Python {v.major}.{v.minor}.{v.micro} ({platform.architecture()[0]}) on {platform.system()} {platform.release()}"
    if v < (3, 11):
        return _check("Python", "error", text, "Install Python 3.12 (see README step 1).")
    if (v.major, v.minor) != (3, 12):
        return _check("Python", "warn", text, "Python 3.12 is the tested version; others may work.")
    return _check("Python", "ok", text)


def _check_data_dir() -> dict:
    d = paths.data_dir()
    try:
        with tempfile.NamedTemporaryFile(dir=d, delete=True):
            pass
        return _check("Data folder", "ok", str(d))
    except OSError as exc:
        return _check("Data folder", "error", f"{d}: {exc}", "Make sure the folder isn't read-only.")


def _on_simulator(ctx: AppContext) -> bool:
    return getattr(ctx.service("trader"), "broker_kind", "") == "simulator"


def _check_keys(ctx: AppContext) -> list[dict]:
    k = ctx.keys.keys
    env = paths.env_file()
    if k.has_alpaca_paper:
        alpaca = _check("Alpaca paper keys", "ok", "set")
    elif _on_simulator(ctx):
        alpaca = _check("Alpaca paper keys", "warn", "not set - trades go to the built-in simulator",
                        "Optional: a free Alpaca account adds the Benzinga news feed, price-model training, backtests "
                        "and crypto. Settings -> API Keys (get them at app.alpaca.markets, Paper account).")
    else:
        alpaca = _check("Alpaca paper keys", "error", "missing",
                        "Settings -> API Keys. Get them at app.alpaca.markets (Paper account) - or use the built-in "
                        "simulator: Settings -> Trading -> Where trades go.")
    out = [
        alpaca,
        _anthropic_key_check(ctx),
        _check("Discord webhook", "ok" if k.has_discord else "warn",
               "set" if k.has_discord else "not set (Discord alerts off)",
               "" if k.has_discord else "Optional. Settings -> API Keys."),
    ]
    out.append(_check(".env file", "ok" if env.exists() else "warn", str(env),
                      "" if env.exists() else "It will be created when you save keys in Settings -> API Keys."))
    return out


def _anthropic_key_check(ctx: AppContext) -> dict:
    if ctx.keys.keys.has_anthropic:
        return _check("Anthropic API key", "ok", "set")
    if ctx.config.settings.ai.engine == "local":
        return _check("Anthropic API key", "ok", "not set - not needed (the free local ML engine is selected)")
    return _check("Anthropic API key", "error", "missing",
                  "Settings -> API Keys (create one at platform.claude.com), or switch Settings -> AI engine "
                  "to the free local engine.")


async def _check_alpaca(ctx: AppContext) -> dict:
    k = ctx.keys.keys
    if not k.has_alpaca_paper:
        if _on_simulator(ctx):
            return _check("Alpaca connection", "ok", "not needed - trades go to the built-in simulator")
        return _check("Alpaca connection", "error", "skipped - no paper keys")

    def call():
        from alpaca.trading.client import TradingClient

        client = TradingClient(k.alpaca_paper_key, k.alpaca_paper_secret, paper=True)
        acct = client.get_account()
        clock = client.get_clock()
        return acct, clock

    try:
        acct, clock = await _with_timeout(asyncio.to_thread(call))
        market = "open" if clock.is_open else "closed"
        return _check("Alpaca connection", "ok",
                      f"Paper account {acct.account_number}: equity ${float(acct.equity):,.2f}, market {market}")
    except Exception as exc:
        return _check("Alpaca connection", "error", f"{type(exc).__name__}: {exc}",
                      "Check the paper keys (they're different from live keys) and your internet connection.")


async def _check_free_data(ctx: AppContext) -> list[dict]:
    """Only while trades go to the built-in simulator: do its free prices (Yahoo Finance) and the free list of US
    stocks (Nasdaq's symbol files) answer?"""
    trader = ctx.service("trader")
    if getattr(trader, "broker_kind", "") != "simulator":
        return []
    data = getattr(trader.broker, "data", None)
    if data is None:
        return []
    out = []
    try:
        price = await _with_timeout(asyncio.to_thread(data.latest_price, "SPY"))
        clock = trader.broker.clock()
        market = "open" if clock.get("is_open") else "closed"
        if price:
            out.append(_check("Simulator prices (free)", "ok", f"Yahoo Finance answered: SPY ${price:,.2f} · market "
                              f"{market} (built-in NYSE calendar)"))
        else:
            out.append(_check("Simulator prices (free)", "error", f"no price from Yahoo Finance ({data.last_error or 'no data'})",
                              "Check your internet connection. Yahoo's free prices sometimes pause for a few minutes "
                              "when it's busy - try again later."))
    except Exception as exc:
        out.append(_check("Simulator prices (free)", "error", f"{type(exc).__name__}: {exc}",
                          "Check your internet connection and try again in a few minutes."))
    try:
        assets = await _with_timeout(asyncio.to_thread(data.all_assets), 30)
        out.append(_check("Stock list (free)", "ok" if assets else "error",
                          f"Nasdaq's symbol files list {len(assets):,} US stocks and funds" if assets else "empty",
                          "" if assets else "Check your internet connection (nasdaqtrader.com)."))
    except Exception as exc:
        out.append(_check("Stock list (free)", "error", f"{type(exc).__name__}: {exc}",
                          "Check your internet connection (nasdaqtrader.com). The list already downloaded keeps working."))
    return out


async def _check_anthropic(ctx: AppContext) -> dict:
    k = ctx.keys.keys
    model = ctx.config.settings.ai.model
    if not k.has_anthropic:
        if ctx.config.settings.ai.engine == "local":
            return _check("Claude API", "ok", "skipped - not needed for the local ML engine")
        return _check("Claude API", "error", "skipped - no API key")
    try:
        import anthropic

        client = anthropic.AsyncAnthropic(api_key=k.anthropic, max_retries=1, timeout=20)
        info = await _with_timeout(client.models.retrieve(model))
        return _check("Claude API", "ok", f"Key works; model {info.id} available")
    except Exception as exc:
        return _check("Claude API", "error", f"{type(exc).__name__}: {exc}",
                      "Check the key at platform.claude.com, that you have credits, and the model name in Settings -> AI.")


async def _check_discord(ctx: AppContext) -> dict:
    k = ctx.keys.keys
    if not k.has_discord:
        return _check("Discord webhook check", "warn", "skipped - no webhook URL")
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(k.discord_webhook)
        if r.status_code == 200:
            name = r.json().get("name", "webhook")
            return _check("Discord webhook check", "ok", f"Webhook '{name}' found")
        return _check("Discord webhook check", "error", f"HTTP {r.status_code}",
                      "Copy the webhook URL again from Discord (Server Settings -> Integrations -> Webhooks).")
    except Exception as exc:
        return _check("Discord webhook check", "error", f"{type(exc).__name__}: {exc}")


async def _check_ntfy(ctx: AppContext) -> list[dict]:
    """Phone alerts (only while they're on): a topic is set up and the ntfy server answers. The topic itself is never
    sent here - only the server's health page is asked."""
    if not ctx.config.settings.alerts.ntfy_enabled:
        return []
    k = ctx.keys.keys
    if not k.has_ntfy:
        why = "the saved topic isn't valid" if k.ntfy_topic else "no topic yet"
        return [_check("Phone alerts (ntfy)", "error", f"on, but {why}",
                       "Settings -> Alerts -> Phone alerts -> Create my topic, then subscribe to it in the ntfy app.")]
    server = ctx.config.settings.alerts.ntfy_server
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(f"{server}/v1/health")
        if r.status_code == 200 and r.json().get("healthy", True):
            return [_check("Phone alerts (ntfy)", "ok", f"topic {masked_topic(k.ntfy_topic)} on {server} - the "
                                                        "server answers (Send test alert checks your phone)")]
        return [_check("Phone alerts (ntfy)", "warn", f"{server} answered HTTP {r.status_code}",
                       "Check the ntfy server address in Settings -> Alerts (leave it as https://ntfy.sh unless you "
                       "run your own).")]
    except Exception as exc:
        return [_check("Phone alerts (ntfy)", "error", f"can't reach {server}: {type(exc).__name__}",
                       "Check your internet connection, and the ntfy server address in Settings -> Alerts.")]


def _check_gpu(ctx: AppContext) -> dict:
    from .audio.cuda_setup import setup_cuda_dll_paths

    setup_cuda_dll_paths()
    info = gpu_info()
    mac = info.get("mac")
    if mac:
        from .system_monitor import describe_gpu

        level, detail = describe_gpu(info)
        if level == "ok":
            fix = ""
        elif not mac.get("apple_silicon"):
            fix = "Pick 'small' or 'base' in Settings -> Transcription."
        elif paths.is_frozen():
            fix = f"{_update_hint()}."
        else:
            fix = "Run run.command again (it installs the Apple-GPU engine on macOS 14+)."
        return _check("Speech-to-text hardware", level, f"{detail} · macOS {mac.get('macos') or '?'}", fix)
    want_cuda = ctx.config.settings.transcription.device in ("cuda", "auto")
    if info["cuda_devices"] and info["cuda_devices"] > 0:
        detail = f"{info['name'] or 'NVIDIA GPU'} (driver {info['driver'] or '?'})"
        try:
            import ctranslate2

            types = sorted(ctranslate2.get_supported_compute_types("cuda"))
            detail += f", compute types: {', '.join(types)}"
        except Exception as exc:
            return _check("GPU (CUDA)", "error", f"{detail}; CUDA libraries failed to load: {exc}",
                          "Update your NVIDIA driver. If it still fails, download the newest NewsTrader release."
                          if paths.is_frozen() else
                          f"Run {UPDATE} to reinstall nvidia-cublas-cu12, and update your NVIDIA driver.")
        return _check("GPU (CUDA)", "ok", detail)
    if not info.get("name"):  # no NVIDIA card at all - the CPU is the expected path, not a fault
        return _check("GPU (CUDA)", "warn", info.get("error") or "No NVIDIA GPU found",
                      "TV transcription runs on the CPU with the 'small' model (slower). Nothing to fix "
                      "unless this PC has an NVIDIA card.")
    status = "error" if want_cuda else "warn"
    detail = info.get("error") or "No CUDA GPU detected"
    if info.get("name"):
        detail = f"{info['name']} found by nvidia-smi, but CTranslate2 can't use it. {detail}"
    return _check("GPU (CUDA)", status, detail,
                  "Update the NVIDIA driver (RTX 50-series needs a 2025+ driver). Transcription falls back to CPU (slow).")


def _check_ffmpeg() -> dict:
    exe = find_ffmpeg()
    if not exe:
        return _check("ffmpeg", "error", "not found",
                      f"{_update_hint()}, or install it with: " + ("brew install ffmpeg" if MAC else "winget install Gyan.FFmpeg"))
    try:
        out = run_quiet([exe, "-hide_banner", "-version"], timeout=10)
        first = (out.stdout or out.stderr).splitlines()[0] if (out.stdout or out.stderr) else "unknown version"
        return _check("ffmpeg", "ok", f"{first} ({exe})")
    except Exception as exc:
        return _check("ffmpeg", "error", f"{exe}: {exc}")


def _check_ytdlp() -> list[dict]:
    out = []
    try:
        import yt_dlp

        out.append(_check("yt-dlp", "ok", f"version {yt_dlp.version.__version__}"))
    except Exception as exc:
        out.append(_check("yt-dlp", "error", str(exc), f"{_update_hint()}."))
    deno = find_deno()
    out.append(_check("Deno (YouTube JavaScript runtime)", "ok" if deno else "warn", deno or "not found",
                      "" if deno else f"{_update_hint()}. Without it some YouTube streams may fail."))
    return out


def _check_ml(ctx: AppContext) -> dict:
    if ctx.config.settings.ai.engine != "local":
        return _check("Local ML engine", "ok", "not in use (Claude engine selected)")
    pipeline = ctx.service("pipeline")
    if pipeline is None:
        return _check("Local ML engine", "warn", "AI engine not running")
    st = pipeline.local.model_status()
    pm = st["price_model"]
    trained = ("price model active" if st["price_model_active"] else
               f"price model not used ({pm['why_inactive']})" if pm else "price model not trained yet")
    if st["sentiment_error"]:
        return _check("Local ML engine", "warn", f"FinBERT unavailable ({st['sentiment_error']}); using the built-in "
                      f"word list · {trained}",
                      "Check your internet connection (one-time ~110 MB download from huggingface.co), then click "
                      "'Retry FinBERT download' in Backtest -> Local ML model.")
    return _check("Local ML engine", "ok", f"Sentiment: {st['sentiment']} · {trained}",
                  "" if st["price_model_active"] else "Optional: Backtest tab -> Local ML model -> Train.")


async def _check_pro_ai(ctx: AppContext) -> list[dict]:
    """Only when Pro AI is turned on: its downloads, its server, and whether the whole model is on the graphics
    card."""
    if not ctx.config.settings.ai.pro_ai.enabled:
        return []
    from .llm.catalog import MODELS_BY_KEY, SERVER_BUILDS

    pro = ctx.service("pro_ai")
    if pro is None:
        return [_check("Pro AI", "warn", "turned on, but the engine isn't running yet")]
    setup = "Settings -> Pro AI -> Set up Pro AI."
    build, model, why = await asyncio.to_thread(pro.chosen)
    if build is None or model is None:
        return [_check("Pro AI files", "error", why or "no model chosen", setup)]
    exe = await asyncio.to_thread(pro.files.installed_server_exe, build)
    path = await asyncio.to_thread(pro.files.model_path, model)
    names = f"{MODELS_BY_KEY[model].label} on the {SERVER_BUILDS[build].label} server"
    if exe and path:
        out = [_check("Pro AI files", "ok", f"{names}: downloaded, size and SHA-256 checked")]
    else:
        missing = " and ".join(x for x, ok in (("the server", exe), (MODELS_BY_KEY[model].label, path)) if not ok)
        return [_check("Pro AI files", "error", f"{missing} not downloaded (or it failed its safety check)", setup)]
    srv = pro.server
    code = await asyncio.to_thread(srv.health) if pro.state == "ready" else None
    if pro.state == "ready" and code == 200:
        out.append(_check("Pro AI server", "ok", "running and answering (only this computer can reach it)"))
    elif pro.state in ("starting", "downloading"):
        out.append(_check("Pro AI server", "warn", pro.message, "Wait a minute and run diagnostics again."))
    else:
        detail = pro.message if pro.state != "ready" else f"not answering (HTTP {code})"
        out.append(_check("Pro AI server", "error", detail,
                          "Settings -> Pro AI -> Start. If it keeps stopping, pick a smaller model."))
        return out
    on_gpu = srv.fully_on_gpu if pro.state == "ready" else None
    if on_gpu is True:
        out.append(_check("Pro AI on the graphics card", "ok", f"the whole model is on the card ({srv.gpu_layers} "
                                                               "layers)"))
    elif on_gpu is False:
        out.append(_check("Pro AI on the graphics card", "warn",
                          f"only {srv.gpu_layers} of {srv.total_layers} layers fit - the rest runs on the processor, "
                          "which is much slower",
                          "Pick a smaller model in Settings -> Pro AI, close programs that use the graphics card, "
                          "or turn off TV transcription."))
    elif pro.state == "ready":
        out.append(_check("Pro AI on the graphics card", "warn", "can't tell (this server build runs on the "
                          "processor, or doesn't say)", "Settings -> Pro AI -> Test my PC shows how fast it is."))
    return out


async def _check_crypto(ctx: AppContext) -> list[dict]:
    """Only when crypto is on: can the account trade it, are the coins in the list tradable, is there a live price,
    and are the safety stops of open crypto positions in place."""
    s = ctx.config.settings.crypto
    if not s.enabled:
        return []
    from .trading import crypto_exits

    trader = ctx.service("trader")
    broker = getattr(trader, "broker", None)
    if getattr(trader, "broker_kind", "") == "simulator":
        return [_check("Crypto", "warn", "turned on, but the built-in simulator can't trade crypto",
                       "Crypto needs an Alpaca paper account: add your keys (Settings -> API keys) and pick Alpaca in "
                       "Settings -> Trading - or turn crypto off.")]
    if broker is None or not getattr(broker, "supports_crypto", False):
        return [_check("Crypto", "error", "turned on, but not connected to Alpaca",
                       "Add your Alpaca paper keys in Settings -> API keys.")]
    try:
        assets = await _with_timeout(asyncio.to_thread(broker.crypto_assets))
    except Exception as exc:
        return [_check("Crypto", "error", f"Couldn't get Alpaca's crypto list: {type(exc).__name__}: {exc}",
                       "Check your internet connection and run diagnostics again.")]
    tradable = {a["symbol"] for a in assets if a.get("tradable")}
    ok = [x for x in s.symbols if x in tradable]
    missing = [x for x in s.symbols if x not in tradable]
    if not ok:
        return [_check("Crypto", "error", f"none of {', '.join(s.symbols)} is tradable on Alpaca",
                       "Settings -> Crypto: use pairs like BTC/USD, ETH/USD, SOL/USD.")]
    out = [_check("Crypto", "warn" if missing else "ok",
                  f"tradable: {', '.join(ok)}" + (f" · not tradable on Alpaca (left out): {', '.join(missing)}"
                                                  if missing else ""),
                  "Remove the ones Alpaca doesn't list in Settings -> Crypto." if missing else "")]
    try:
        price = await _with_timeout(asyncio.to_thread(broker.latest_price, ok[0]))
        out.append(_check("Crypto prices", "ok" if price else "warn",
                          f"{ok[0]} ${price:,.2f} (Alpaca crypto data, 24/7)" if price else f"no price for {ok[0]}",
                          "" if price else "Try again in a minute."))
    except Exception as exc:
        out.append(_check("Crypto prices", "error", f"{type(exc).__name__}: {exc}"))
    if ctx.state.mode == "live":
        out.append(_check("Crypto in LIVE mode", "warn", "crypto is paper only - no crypto is bought while LIVE "
                          "trading is on"))
    plans = crypto_exits.open_plans(ctx.db, broker.mode)
    if plans:
        try:
            orders = await _with_timeout(asyncio.to_thread(broker.orders, "open", 500))
            live = {o["id"] for o in orders}
            unprotected = [p["symbol"] for p in plans if p["status"] == "active" and p["stop_order_id"] not in live]
        except Exception as exc:
            return out + [_check("Crypto safety stops", "error", f"{type(exc).__name__}: {exc}")]
        if unprotected:
            out.append(_check("Crypto safety stops", "warn", f"no working safety stop yet for {', '.join(unprotected)}",
                              "NewsTrader puts it back within a minute while trading is armed (the kill switch "
                              "cancels them)."))
        else:
            n = sum(1 for p in plans if p["status"] == "active")
            out.append(_check("Crypto safety stops", "ok", f"{n} crypto position{'' if n == 1 else 's'} protected "
                              "by a stop held at Alpaca · take-profits watched while NewsTrader is open"))
    return out


BONK = "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263"  # a long-lived Solana coin RugCheck always knows


async def _check_solana(ctx: AppContext) -> list[dict]:
    """Only when the Solana paper desk is on: does each of its free, read-only data sources answer?"""
    s = ctx.config.settings.solana
    if not s.enabled:
        return []
    from .solana.data import SolanaData
    from .solana.parsers import SOL_MINT, rpc_host

    desk = ctx.service("solana")
    data = getattr(desk, "data", None)
    own = data is None
    if own:
        data = SolanaData(rpc_url=s.rpc_url)
    state = f" · {desk.summary()['text']}" if desk is not None else ""
    out = [_check("Solana paper desk", "ok", f"PAPER ONLY - pretend SOL, no wallet, never a real trade{state}")]
    host = rpc_host(s.rpc_url)

    async def one(name: str, coro, ok_text, fix: str) -> dict:
        try:
            return _check(name, "ok", ok_text(await _with_timeout(coro, 25)))
        except Exception as exc:
            return _check(name, "error", f"{type(exc).__name__}: {exc}", fix)

    try:
        out += await asyncio.gather(
            one("Solana: GeckoTerminal (new pools)", data.new_pools(max_wait=20),
                lambda pools: f"answered: {len(pools)} new pools",
                "Check your internet connection. GeckoTerminal allows about 30 calls a minute for everyone - try again "
                "in a minute."),
            one(f"Solana network ({host or 'free public RPC'})", data.mint_account(SOL_MINT, max_wait=20),
                lambda m: f"answered: read the SOL coin ({m.program}, {m.decimals} decimals)",
                "Check your internet connection" + (" and your RPC address (Settings -> Solana (paper))." if host
                                                    else ". The free public RPC is sometimes busy - try again later.")),
            one("Solana: Jupiter (prices and quotes)", data.sol_usd(max_wait=20), lambda usd: f"answered: SOL ${usd:,.2f}",
                "Check your internet connection. Jupiter's free allowance is small - try again in a minute."),
            one("Solana: RugCheck (risk reports)", data.rugcheck(BONK, max_wait=20), lambda _r: "answered: read a risk report",
                "Check your internet connection (api.rugcheck.xyz). It is sometimes slow - try again later."))
    finally:
        if own:
            await data.close()
    return out


async def run_diagnostics(ctx: AppContext) -> dict:
    where = " (trades go to the built-in simulator)" if _on_simulator(ctx) and ctx.state.mode == "paper" else ""
    checks: list[dict] = [_check("NewsTrader", "ok", f"version {__version__}, {ctx.state.mode.upper()} mode{where}"),
                          _check_python(), _check_data_dir()]
    checks += _check_keys(ctx)
    net = await asyncio.gather(_check_alpaca(ctx), _check_anthropic(ctx), _check_discord(ctx), _check_ntfy(ctx),
                               return_exceptions=True)
    for item in net:
        if isinstance(item, list):
            checks += item
        else:
            checks.append(item if isinstance(item, dict) else _check("Network check", "error", str(item)))
    try:
        checks += await _with_timeout(_check_free_data(ctx), 60)
    except Exception as exc:
        checks.append(_check("Simulator prices (free)", "error", f"{type(exc).__name__}: {exc}"))
    checks.append(await asyncio.to_thread(_check_gpu, ctx))
    checks.append(await asyncio.to_thread(_check_ffmpeg))
    checks += await asyncio.to_thread(_check_ytdlp)
    checks.append(_check_ml(ctx))
    try:
        checks += await _with_timeout(_check_pro_ai(ctx), 30)
    except Exception as exc:
        checks.append(_check("Pro AI", "error", f"{type(exc).__name__}: {exc}"))
    try:
        checks += await _with_timeout(_check_crypto(ctx), 40)
    except Exception as exc:
        checks.append(_check("Crypto", "error", f"{type(exc).__name__}: {exc}"))
    try:
        checks += await _with_timeout(_check_solana(ctx), 60)
    except Exception as exc:
        checks.append(_check("Solana paper desk", "error", f"{type(exc).__name__}: {exc}"))
    summary = {s: sum(1 for c in checks if c["status"] == s) for s in ("ok", "warn", "error")}
    log.info("Diagnostics: %d ok, %d warnings, %d errors", summary["ok"], summary["warn"], summary["error"])
    return {"checks": checks, "summary": summary}
