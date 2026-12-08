"""Phone alerts through ntfy: the topic (a secret, kept in .env), the message format, the gentle queue and the
Settings -> Alerts endpoints. All HTTP is mocked."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from types import SimpleNamespace

import httpx
import pytest

from newstrader.alerts import ntfy
from newstrader.alerts.manager import AlertManager

TOPIC = "newstrader-AbCdEfGhIjKlMnOpQrStUvWx"


class Phone:
    """Stands in for the ntfy server: records each post and answers with the given statuses."""

    def __init__(self, statuses=None, retry_after="0"):
        self.requests: list[httpx.Request] = []
        self.statuses = list(statuses or [])
        self.retry_after = retry_after

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/health":
            return httpx.Response(200, json={"healthy": True})
        self.requests.append(request)
        status = self.statuses.pop(0) if self.statuses else 200
        if status == "boom":
            raise httpx.ConnectError("connection refused")
        if status == 429:
            return httpx.Response(429, headers={"Retry-After": self.retry_after}, text="limit reached")
        return httpx.Response(status, json={"id": "x"})


@pytest.fixture
async def phone(ctx):
    ctx.keys.update({"NTFY_TOPIC": TOPIC})
    ctx.config.update({"alerts": {"ntfy_enabled": True, "desktop_enabled": False, "discord_enabled": False}})
    server = Phone()
    client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    mgr = AlertManager(ctx, http_client=client, desktop=lambda *a: True)
    mgr.ntfy.gap = 0
    ctx.loop = asyncio.get_running_loop()
    ctx.bus.bind_loop(ctx.loop)
    await mgr.start()
    yield SimpleNamespace(ctx=ctx, mgr=mgr, server=server)
    await mgr.stop()
    await client.aclose()


# ------------------------------------------------------------------ the topic and the message
def test_new_topic_is_long_random_and_valid():
    a, b = ntfy.new_topic(), ntfy.new_topic()
    assert a != b and a.startswith("newstrader-") and len(a) == len("newstrader-") + 24
    assert ntfy.valid_topic(a) and ntfy.valid_topic(TOPIC)
    assert not ntfy.valid_topic("") and not ntfy.valid_topic("has space") and not ntfy.valid_topic("a/b")
    masked = ntfy.masked_topic(TOPIC)
    assert masked == "newstrader-••••UvWx" and TOPIC not in masked


def test_server_address_must_be_https():
    assert ntfy.check_server("") == "https://ntfy.sh"
    assert ntfy.check_server(" https://ntfy.example.com/ ") == "https://ntfy.example.com"
    for bad in ("http://ntfy.sh", "ntfy.sh", "https://user:pw@ntfy.sh", "https://ntfy.sh/?x=1", "ftp://ntfy.sh"):
        with pytest.raises(ValueError):
            ntfy.check_server(bad)


def test_server_setting_validated(ctx):
    from pydantic import ValidationError

    assert ctx.config.settings.alerts.ntfy_enabled is False  # off by default
    assert ctx.config.settings.alerts.ntfy_server == "https://ntfy.sh"
    with pytest.raises(ValidationError):
        ctx.config.update({"alerts": {"ntfy_server": "http://ntfy.example.com"}})
    ctx.config.update({"alerts": {"ntfy_server": "https://ntfy.example.com/"}})
    assert ctx.config.settings.alerts.ntfy_server == "https://ntfy.example.com"


def test_message_format():
    headers, body = ntfy.build_request("Bought 4 AAPL", "Confidence 88 · stop $220", "trade", "trade_placed")
    assert headers["Title"] == "Bought 4 AAPL" and headers["Priority"] == "3"
    assert headers["Tags"] == "chart_with_upwards_trend,paper"
    assert body.decode("utf-8") == "Confidence 88 · stop $220"  # plain text, no markdown
    for kind in ("error", "kill_switch", "daily_loss_limit"):
        assert ntfy.build_request("x", "", "error", kind)[0]["Priority"] == "4"  # high
    assert ntfy.build_request("Killed", "", "error", "kill_switch", "live")[0]["Tags"] == "rotating_light,LIVE"
    # no message: the title is the body; a non-ASCII title is RFC 2047-encoded so the header stays ASCII
    headers, body = ntfy.build_request("Manual review: AAPL bullish · 72\nline", "", "warn", "manual_review")
    assert body == b"Manual review: AAPL bullish \xc2\xb7 72\nline"
    assert headers["Title"].startswith("=?UTF-8?B?") and headers["Title"].isascii()
    decoded = base64.b64decode(headers["Title"][10:-2]).decode("utf-8")
    assert decoded == "Manual review: AAPL bullish · 72 line"


# ------------------------------------------------------------------ the alert manager
async def test_alerts_go_to_the_phone(phone):
    res = await phone.mgr.send("trade_placed", "Bought 4 AAPL (~$920)", "Confidence 88", "trade")
    assert res["ntfy"] == "queued"
    await phone.mgr.ntfy.flush()
    (req,) = phone.server.requests
    assert str(req.url) == f"https://ntfy.sh/{TOPIC}" and req.method == "POST"
    assert req.headers["Title"] == "Bought 4 AAPL (~$920)" and req.headers["Priority"] == "3"
    assert req.content == b"Confidence 88"
    await phone.mgr.send("kill_switch", "KILL SWITCH ENGAGED", "", "error")
    await phone.mgr.ntfy.flush()
    assert phone.server.requests[-1].headers["Priority"] == "4"


async def test_phone_follows_the_toggles(phone):
    phone.ctx.config.update({"alerts": {"on_manual_review": False}})
    res = await phone.mgr.send("manual_review", "Review AAPL", "", "warn")
    assert res["skipped"] and res["ntfy"] is False
    phone.ctx.config.update({"alerts": {"ntfy_enabled": False}})
    res = await phone.mgr.send("error", "Boom", "", "error")
    assert res["ntfy"] is False
    await phone.mgr.ntfy.flush()
    assert phone.server.requests == []


async def test_custom_server(phone):
    phone.ctx.config.update({"alerts": {"ntfy_server": "https://push.example.org"}})
    await phone.mgr.send("error", "Boom", "", "error")
    await phone.mgr.ntfy.flush()
    assert str(phone.server.requests[0].url) == f"https://push.example.org/{TOPIC}"


async def test_too_many_waits_and_retries(phone):
    phone.server.statuses = [429, 200]
    await phone.mgr.send("trade_filled", "Filled", "", "trade")
    await phone.mgr.ntfy.flush()
    assert len(phone.server.requests) == 2 and phone.mgr.ntfy.sent == 1


def test_retry_after_is_read_and_capped():
    r = httpx.Response(429, headers={"Retry-After": "7"})
    assert ntfy._retry_after(r) == 7
    assert ntfy._retry_after(httpx.Response(429)) == 5.0  # no header: a gentle default
    r = httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"})
    assert ntfy._retry_after(r) == 0  # a time already past


async def test_failures_are_warnings_never_raised(phone, caplog):
    phone.server.statuses = ["boom", 500]
    with caplog.at_level(logging.WARNING, logger="newstrader.alerts.ntfy"):
        await phone.mgr.send("error", "First", "", "error")
        await phone.mgr.send("error", "Second", "", "error")
        await phone.mgr.ntfy.flush()
    assert phone.mgr.ntfy.last_error == "HTTP 500"
    text = caplog.text
    assert "not sent" in text and "ConnectError" in text and "HTTP 500" in text
    assert TOPIC not in text and "newstrader-••••UvWx" in text  # never logged in full
    # the queue keeps working afterwards
    await phone.mgr.send("error", "Third", "", "error")
    await phone.mgr.ntfy.flush()
    assert phone.mgr.ntfy.sent == 1


async def test_queue_is_bounded(ctx):
    q = ntfy.NtfyQueue(client=lambda: None, target=lambda: None)  # not started: nothing is sent
    for i in range(ntfy.QUEUE_SIZE):
        assert q.put(ntfy.Alert(f"a{i}", ""))
    assert not q.put(ntfy.Alert("one too many", ""))


async def test_test_alert_goes_straight_to_the_phone(phone):
    phone.ctx.config.update({"alerts": {"ntfy_enabled": False}})  # the test ignores the on/off switch
    res = await phone.mgr.test()
    assert res["ntfy"] is True and len(phone.server.requests) == 1
    ok, why = await phone.mgr.test_phone()
    assert ok and why == "sent" and phone.server.requests[-1].headers["Title"] == "Test alert from NewsTrader"
    phone.server.statuses = [403]
    ok, why = await phone.mgr.test_phone()
    assert not ok and "refused the topic" in why
    assert any(c["component"] == "alerts" and c["level"] == "warn" for c in phone.ctx.state.components())


async def test_status_line_shows_only_a_masked_topic(phone):
    status = next(c for c in phone.ctx.state.components() if c["component"] == "alerts")
    assert "phone alerts ready" in status["detail"] and TOPIC not in status["detail"]
    phone.ctx.keys.update({"NTFY_TOPIC": ""})
    await phone.mgr.on_keys_changed()
    status = next(c for c in phone.ctx.state.components() if c["component"] == "alerts")
    assert status["level"] == "warn" and "no topic yet" in status["detail"]


# ------------------------------------------------------------------ Settings -> Alerts (API) and diagnostics
def test_create_topic_saves_it_in_env_not_config(client, ctx, isolated_paths):
    from newstrader import paths

    r = client.get("/api/alerts/ntfy").json()
    assert r == {"enabled": False, "server": "https://ntfy.sh", "default_server": "https://ntfy.sh", "topic": "",
                 "has_topic": False, "topic_invalid": False, "last_error": ""}
    assert client.post("/api/alerts/ntfy/test").status_code == 400  # no topic yet
    r = client.post("/api/alerts/ntfy/topic").json()
    topic = r["topic"]
    assert r["has_topic"] and ntfy.valid_topic(topic) and topic.startswith("newstrader-")
    assert ctx.keys.keys.ntfy_topic == topic
    assert topic in (isolated_paths / ".env").read_text(encoding="utf-8")
    assert topic not in paths.config_file().read_text(encoding="utf-8")
    keys = {k["name"]: k for k in client.get("/api/keys").json()["keys"]}
    assert keys["NTFY_TOPIC"]["set"] and topic not in keys["NTFY_TOPIC"]["masked"]
    assert client.post("/api/alerts/ntfy/topic").json()["topic"] != topic  # a new one replaces it


def test_phone_test_endpoint(client, ctx):
    ctx.keys.update({"NTFY_TOPIC": TOPIC})

    async def test_phone():
        return True, "sent"

    ctx.services["alerts"] = SimpleNamespace(test_phone=test_phone, ntfy=SimpleNamespace(last_error=""))
    assert client.post("/api/alerts/ntfy/test").json() == {"ok": True, "detail": "sent"}
    ctx.keys.update({"NTFY_TOPIC": "not a topic!"})
    r = client.get("/api/alerts/ntfy").json()
    assert r["topic_invalid"] and not r["has_topic"] and r["topic"] == ""


async def test_diagnostics_check(ctx, monkeypatch):
    from newstrader import diagnostics

    assert await diagnostics._check_ntfy(ctx) == []  # off: not checked
    ctx.config.update({"alerts": {"ntfy_enabled": True}})
    (check,) = await diagnostics._check_ntfy(ctx)
    assert check["status"] == "error" and "no topic yet" in check["detail"]
    ctx.keys.update({"NTFY_TOPIC": TOPIC})
    server = Phone()
    real = httpx.AsyncClient
    monkeypatch.setattr(diagnostics.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(server), **kw))
    (check,) = await diagnostics._check_ntfy(ctx)
    assert check["status"] == "ok" and TOPIC not in json.dumps(check) and server.requests == []  # topic never sent
