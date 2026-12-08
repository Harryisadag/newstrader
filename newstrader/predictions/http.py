"""JSON requests to one host, through that host's rate limit.

Every call waits for the host's limiter (solana/limiter.py: calls spaced out, a cap per minute, and a pause after a
429 for as long as the host asks). A 429 or a 5xx answer is tried again a few times with a growing pause; anything
else that goes wrong raises DataError with a plain message.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx

from ..solana.limiter import Limiter
from ..solana.parsers import RateLimited as LimiterBusy
from .models import DataError, RateLimited

log = logging.getLogger(__name__)

UA = "NewsTrader (paper prediction markets)"
TIMEOUT = 12.0
RETRY_PAUSES = (1.0, 2.0, 4.0)  # after a 429 / 5xx / timeout
MAX_RETRY_PAUSE = 10.0  # a 429 asking for longer than this isn't waited for here


class JsonSource:
    """One host. `get` / `request` return the decoded JSON; health is kept for the tab and the diagnostics."""

    def __init__(self, name: str, base: str, limiter: Limiter, client: httpx.AsyncClient | None = None,
                 headers: dict | None = None, sleep=asyncio.sleep, wall=time.time, retries: int = 3):
        self.name = name
        self.base = base.rstrip("/")
        self.limiter = limiter
        self._client = client
        self._own_client = client is None
        self.headers = dict(headers or {})
        self._sleep = sleep
        self._wall = wall
        self.retries = retries
        self.health = {"calls": 0, "limited": 0, "errors": 0, "ok_at": None, "error": None, "error_at": None}

    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(headers={"User-Agent": UA, "Accept": "application/json"},
                                             timeout=TIMEOUT, follow_redirects=False)
        return self._client

    async def close(self) -> None:
        if self._own_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    def _bad(self, message: str) -> DataError:
        self.health.update(errors=self.health["errors"] + 1, error=message, error_at=self._wall())
        return DataError(message)

    async def get(self, path: str, params: dict | None = None, max_wait: float = 20.0) -> Any:
        return await self.request("GET", path, params=params, max_wait=max_wait)

    async def request(self, method: str, path: str, params: dict | None = None, body: Any = None,
                      max_wait: float = 20.0, ok_statuses: tuple[int, ...] = ()) -> Any:
        url = f"{self.base}{path}"
        clean = {k: v for k, v in (params or {}).items() if v not in (None, "")}
        for attempt in range(self.retries + 1):
            try:
                await self.limiter.acquire(max_wait)
            except LimiterBusy as exc:
                self.health["limited"] += 1
                raise RateLimited(str(exc)) from exc
            self.health["calls"] += 1
            pause = RETRY_PAUSES[min(attempt, len(RETRY_PAUSES) - 1)]
            try:
                r = await self.client().request(method, url, params=clean or None, json=body, headers=self.headers,
                                                timeout=TIMEOUT)
            except httpx.TimeoutException as exc:
                if attempt < self.retries:
                    await self._sleep(pause)
                    continue
                raise self._bad(f"{self.name} didn't answer within {TIMEOUT:.0f} s") from exc
            except httpx.HTTPError as exc:
                raise self._bad(f"{self.name} couldn't be reached ({type(exc).__name__})") from exc
            if r.status_code == 429:
                self.health["limited"] += 1
                wait = self.limiter.hit_limit(r.headers)
                if attempt < self.retries and wait <= MAX_RETRY_PAUSE:
                    continue  # the limiter holds the next call back for as long as the host asked
                why = f"{self.name} says too many requests - waiting {wait:.0f} s before asking again"
                self.health.update(error=why, error_at=self._wall())
                raise RateLimited(why)
            if r.status_code >= 500 and attempt < self.retries:
                await self._sleep(pause)
                continue
            if r.status_code >= 400 and r.status_code not in ok_statuses:
                raise self._bad(f"{self.name} answered HTTP {r.status_code}: {error_text(r)}")
            self.limiter.ok()
            if not r.content:
                payload = None
            else:
                try:
                    payload = r.json()
                except ValueError as exc:
                    raise self._bad(f"{self.name} answered HTTP {r.status_code} without data") from exc
            self.health.update(ok_at=self._wall(), error=None)
            return payload
        raise self._bad(f"{self.name} kept failing")  # pragma: no cover - the loop always returns or raises


def error_text(r: httpx.Response) -> str:
    """The reason a host gave, briefly."""
    try:
        data = r.json()
    except ValueError:
        return (r.text or "")[:200].strip() or "no reason given"
    if isinstance(data, dict):
        for key in ("message", "error", "detail", "msg"):
            v = data.get(key)
            if isinstance(v, dict):
                v = v.get("message") or v.get("code")
            if v:
                return str(v)[:200]
    return str(data)[:200]
