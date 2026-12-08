"""Phone alerts through ntfy (https://ntfy.sh), a free push service: each alert is posted to your topic and the free
ntfy app on your phone shows it.

Anyone who knows the topic can read the alerts, so it is treated like a password: it lives in the .env file (keys.py),
the app makes a long random one, and it is never logged in full. Alerts are queued and sent one at a time, a second
apart; when the server says "too many" (HTTP 429) the queue waits as long as it asks. A failed alert is logged as a
warning, never raised.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import re
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

import httpx

log = logging.getLogger(__name__)

DEFAULT_SERVER = "https://ntfy.sh"
TOPIC_PREFIX = "newstrader-"
_TOPIC_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
HIGH_PRIORITY = {"error", "kill_switch", "daily_loss_limit"}  # ntfy priority 4 ("high"); everything else 3
TAGS = {"trade": "chart_with_upwards_trend", "error": "rotating_light", "warn": "warning",
        "success": "white_check_mark", "info": "information_source"}
GAP_SECONDS = 1.0  # between two queued alerts
MAX_WAIT = 60.0  # the longest a "too many" answer is waited out
QUEUE_SIZE = 50
ATTEMPTS = 3


def new_topic() -> str:
    """A long random topic nobody can guess: "newstrader-" + 24 url-safe characters."""
    return TOPIC_PREFIX + secrets.token_urlsafe(18)


def valid_topic(topic: str | None) -> bool:
    return bool(_TOPIC_RE.match(topic or ""))


def masked_topic(topic: str | None) -> str:
    """The topic as it may be shown in logs and status lines (only its last 4 characters)."""
    if not topic:
        return ""
    head = TOPIC_PREFIX if topic.startswith(TOPIC_PREFIX) else ""
    return f"{head}••••{topic[-4:]}"


def check_server(url: str | None) -> str:
    """The ntfy server address, tidied ("" = the free ntfy.sh). Only https://, no user name or password in it."""
    url = (url or "").strip().rstrip("/")
    if not url:
        return DEFAULT_SERVER
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError("the ntfy server must be an https:// address, like https://ntfy.sh")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("the ntfy server address must be just https://host (no name, password or ?...)")
    return url


def _header(text: str, limit: int = 250) -> str:
    """A header value: one line, and non-ASCII text RFC 2047-encoded (ntfy decodes it), so any title works."""
    text = " ".join((text or "").split())[:limit]
    if text.isascii():
        return text
    return "=?UTF-8?B?" + base64.b64encode(text.encode("utf-8")).decode("ascii") + "?="


def build_request(title: str, message: str, level: str = "info", kind: str = "", mode: str = "paper"
                  ) -> tuple[dict[str, str], bytes]:
    """(headers, body) for one alert: a short title, the message as plain text, its priority and tags."""
    tags = [TAGS.get(level, TAGS["info"]), "LIVE" if mode == "live" else "paper"]
    headers = {"Title": _header(title or "NewsTrader"), "Priority": "4" if kind in HIGH_PRIORITY else "3",
               "Tags": ",".join(tags)}
    body = (message or "").strip() or (title or "NewsTrader")
    return headers, body[:3500].encode("utf-8")


def _retry_after(response: httpx.Response) -> float:
    value = response.headers.get("Retry-After", "")
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    with contextlib.suppress(Exception):
        return max(0.0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds())
    return 5.0


@dataclass
class Alert:
    title: str
    message: str
    level: str = "info"
    kind: str = ""
    mode: str = "paper"


async def post(client: httpx.AsyncClient, server: str, topic: str, alert: Alert) -> tuple[bool, str, float | None]:
    """Send one alert. (sent, why, seconds to wait when the server said "too many", else None). Never raises."""
    headers, body = build_request(alert.title, alert.message, alert.level, alert.kind, alert.mode)
    try:
        r = await client.post(f"{server}/{topic}", content=body, headers=headers, timeout=15)
    except httpx.HTTPError as exc:
        return False, f"network error: {type(exc).__name__}", None
    if r.status_code == 200:
        return True, "sent", None
    if r.status_code == 429:
        return False, "the ntfy server says too many alerts - waiting", min(_retry_after(r), MAX_WAIT)
    if r.status_code in (401, 403):
        return False, "the ntfy server refused the topic (it may be reserved by someone else - create a new one)", None
    return False, f"HTTP {r.status_code}", None


class NtfyQueue:
    """Sends queued alerts one at a time, gently. `client` / `target` are read when each alert is sent."""

    def __init__(self, client=None, target=None, gap: float = GAP_SECONDS):
        self._client = client  # () -> httpx.AsyncClient | None
        self._target = target  # () -> (server, topic) | None
        self.gap = gap
        self._queue: asyncio.Queue[Alert] = asyncio.Queue(maxsize=QUEUE_SIZE)
        self._task: asyncio.Task | None = None
        self.last_error = ""
        self.sent = 0

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="ntfy-alerts")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None

    def put(self, alert: Alert) -> bool:
        """Queue an alert (False when the queue is full - it is dropped with a warning)."""
        try:
            self._queue.put_nowait(alert)
            return True
        except asyncio.QueueFull:
            log.warning("Phone alert dropped (too many waiting): %s", alert.title[:80])
            return False

    async def flush(self, timeout: float = 10.0) -> None:
        """Wait until every queued alert was sent or given up on (tests)."""
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._queue.join(), timeout)

    async def send_now(self, alert: Alert, retry: bool = True) -> tuple[bool, str]:
        """Send straight away (the test button): waits out one "too many" answer of up to 10 s."""
        target = self._target() if self._target else None
        client = self._client() if self._client else None
        if not target or client is None:
            return False, "not set up"
        server, topic = target
        ok, why, wait = await post(client, server, topic, alert)
        if not ok and wait is not None and retry and wait <= 10:
            await asyncio.sleep(wait)
            ok, why, _ = await post(client, server, topic, alert)
        self._note(ok, why, topic)
        return ok, why

    async def _run(self) -> None:
        while True:
            alert = await self._queue.get()
            try:
                await self._deliver(alert)
            except Exception as exc:  # never let one alert stop the queue
                log.warning("Phone alert failed: %s", type(exc).__name__)
            finally:
                self._queue.task_done()
            await asyncio.sleep(self.gap)

    async def _deliver(self, alert: Alert) -> None:
        for _ in range(ATTEMPTS):
            target = self._target() if self._target else None
            client = self._client() if self._client else None
            if not target or client is None:
                return  # turned off (or the topic removed) while it waited
            server, topic = target
            ok, why, wait = await post(client, server, topic, alert)
            self._note(ok, why, topic)
            if ok or wait is None:
                return
            await asyncio.sleep(wait)

    def _note(self, ok: bool, why: str, topic: str) -> None:
        if ok:
            self.sent += 1
            self.last_error = ""
        else:
            self.last_error = why
            log.warning("Phone alert (ntfy topic %s) not sent: %s", masked_topic(topic), why)
