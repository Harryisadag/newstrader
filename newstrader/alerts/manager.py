"""Sends alerts to the in-app toast area, desktop pop-ups (Windows / Mac), Discord and phones (ntfy), following
Settings -> Alerts.

Alert kinds: trade_placed, trade_filled, manual_review, error, daily_loss_limit, spend_cap, kill_switch,
market_spike (a watched stock suddenly jumps/drops), market_move (a big market-wide move).
Errors logged anywhere in the app are also turned into "error" alerts (throttled so you don't get spammed).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque

import httpx

from ..context import AppContext
from ..db import iso
from .desktop import desktop_supported, show_desktop
from .discord import build_payload, send_discord
from .ntfy import Alert, NtfyQueue, masked_topic

log = logging.getLogger(__name__)

KIND_SETTING = {
    "trade_placed": "on_trade_placed",
    "trade_filled": "on_trade_filled",
    "manual_review": "on_manual_review",
    "error": "on_error",
    "daily_loss_limit": "on_daily_loss_limit",
    "spend_cap": "on_spend_cap",
    "kill_switch": "on_kill_switch",
    "market_spike": "on_market_spike",
    "market_move": "on_market_move",
}
TOAST_KIND = {"trade": "trade", "error": "error", "warn": "warn", "success": "success", "info": "info"}
DEDUPE_SECONDS = 60
ERROR_THROTTLE_SECONDS = 300


class _ErrorLogForwarder(logging.Handler):
    def __init__(self, manager: AlertManager):
        super().__init__(level=logging.ERROR)
        self.manager = manager
        self._last: dict[str, float] = {}

    def emit(self, record: logging.LogRecord) -> None:
        if not record.name.startswith("newstrader") or record.name.startswith("newstrader.alerts"):
            return
        try:
            msg = record.getMessage()
            key = f"{record.name}:{msg[:60]}"
            now = time.monotonic()
            last = self._last.get(key)
            if last is not None and now - last < ERROR_THROTTLE_SECONDS:
                return
            self._last[key] = now
            loop = self.manager.ctx.loop
            if loop is not None and not loop.is_closed():
                loop.call_soon_threadsafe(lambda: asyncio.ensure_future(
                    self.manager.send("error", "NewsTrader error", f"{msg}\n({record.name})", "error")))
        except Exception:
            pass


class AlertManager:
    name = "alerts"

    def __init__(self, ctx: AppContext, http_client: httpx.AsyncClient | None = None, desktop=show_desktop):
        self.ctx = ctx
        self._client = http_client
        self._own_client = http_client is None
        self._desktop = desktop
        self._recent: dict[str, float] = {}
        self.history: deque[dict] = deque(maxlen=200)
        self._handler: _ErrorLogForwarder | None = None
        self.ntfy = NtfyQueue(client=lambda: self._client, target=self._ntfy_target)

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient()
        self._handler = _ErrorLogForwarder(self)
        logging.getLogger().addHandler(self._handler)
        self.ntfy.start()
        self._update_status()
        seen = {"ntfy": self.ctx.config.settings.alerts.ntfy_enabled}

        def on_settings(settings) -> None:  # called from whichever thread saved the settings
            if settings.alerts.ntfy_enabled != seen["ntfy"]:
                seen["ntfy"] = settings.alerts.ntfy_enabled
                self._update_status()

        self.ctx.config.on_change(on_settings)

    async def stop(self) -> None:
        if self._handler is not None:
            logging.getLogger().removeHandler(self._handler)
        await self.ntfy.stop()
        if self._own_client and self._client is not None:
            await self._client.aclose()

    def _ntfy_target(self) -> tuple[str, str] | None:
        """(server, topic) for phone alerts, or None when no topic is set up."""
        k = self.ctx.keys.keys
        return (self.ctx.config.settings.alerts.ntfy_server, k.ntfy_topic) if k.has_ntfy else None

    async def on_keys_changed(self) -> None:
        self._update_status()

    def _update_status(self) -> None:
        k = self.ctx.keys.keys
        detail = ["desktop pop-ups ready" if desktop_supported() else "desktop pop-ups: Windows/Mac only",
                  "Discord ready" if k.has_discord else "Discord: no webhook URL"]
        level = "ok" if k.has_discord or desktop_supported() else "warn"
        if self.ctx.config.settings.alerts.ntfy_enabled:
            if k.has_ntfy:
                detail.append(f"phone alerts ready (topic {masked_topic(k.ntfy_topic)})")
                level = "ok"
            else:
                detail.append("phone alerts: no topic yet (Settings -> Alerts -> Create my topic)")
                level = "warn"
        self.ctx.state.set_status("alerts", level, " · ".join(detail))

    def _enabled(self, kind: str) -> bool:
        a = self.ctx.config.settings.alerts
        attr = KIND_SETTING.get(kind)
        return True if attr is None else bool(getattr(a, attr))

    async def send(self, kind: str, title: str, message: str = "", level: str = "info", force: bool = False,
                   fields: dict | None = None) -> dict:
        """Returns what was delivered: {"toast": bool, "desktop": bool, "discord": bool|str, "ntfy": bool|str}.
        Phone alerts are queued ("queued"), except with `force` (the test alert), which sends them straight away."""
        result = {"toast": True, "desktop": False, "discord": False, "ntfy": False, "skipped": None}
        self.ctx.bus.publish("toast", {"kind": TOAST_KIND.get(level, "info"), "title": title, "message": message})
        self.history.appendleft({"ts": iso(), "kind": kind, "title": title, "message": message, "level": level})

        if not force:
            if not self._enabled(kind):
                result["skipped"] = "this alert type is turned off"
                return result
            key = f"{kind}:{title}"
            now = time.monotonic()
            last = self._recent.get(key)
            if last is not None and now - last < DEDUPE_SECONDS:
                result["skipped"] = "duplicate within 60s"
                return result
            self._recent[key] = now
            if len(self._recent) > 500:
                self._recent = {k: v for k, v in self._recent.items() if now - v < DEDUPE_SECONDS}

        settings = self.ctx.config.settings.alerts
        tasks = []
        if settings.desktop_enabled or force:
            tasks.append(("desktop", asyncio.to_thread(self._desktop, title, message, level)))
        k = self.ctx.keys.keys
        if (settings.discord_enabled or force) and k.has_discord and self._client is not None:
            payload = build_payload(title, message, level, self.ctx.state.mode, fields)
            tasks.append(("discord", send_discord(self._client, k.discord_webhook, payload)))
        if (settings.ntfy_enabled or force) and k.has_ntfy:
            phone = Alert(title, message, level, kind, self.ctx.state.mode)
            if force:
                tasks.append(("ntfy", self.ntfy.send_now(phone)))
            else:
                result["ntfy"] = "queued" if self.ntfy.put(phone) else "dropped - too many waiting"
        if tasks:
            outs = await asyncio.gather(*(t for _, t in tasks), return_exceptions=True)
            for (name, _), out in zip(tasks, outs, strict=True):
                if isinstance(out, Exception):
                    result[name] = f"failed: {out}"
                elif name in ("discord", "ntfy"):
                    ok, why = out
                    result[name] = True if ok else why
                    if not ok:
                        label = "Discord" if name == "discord" else "Phone alerts"
                        self.ctx.state.set_status("alerts", "warn", f"{label}: {why}")
                else:
                    result[name] = bool(out)
        return result

    async def test(self) -> dict:
        res = await self.send("test", "Test alert from NewsTrader",
                              "If you can read this, alerts are working.", "success", force=True)
        with contextlib.suppress(Exception):
            if res.get("discord") is True or res.get("ntfy") is True:
                self._update_status()
        return res

    async def test_phone(self) -> tuple[bool, str]:
        """A test alert to the phone only (Settings -> Alerts -> Phone alerts), sent straight away."""
        ok, why = await self.ntfy.send_now(Alert("Test alert from NewsTrader",
                                                 "If you can read this on your phone, phone alerts are working.",
                                                 "success", "test", self.ctx.state.mode))
        if ok:
            self._update_status()
        else:
            self.ctx.state.set_status("alerts", "warn", f"Phone alerts: {why}")
        return ok, why
