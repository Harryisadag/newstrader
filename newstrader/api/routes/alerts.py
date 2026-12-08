from __future__ import annotations

from fastapi import APIRouter, Depends

from ...alerts.ntfy import DEFAULT_SERVER, new_topic
from ...context import AppContext
from ..deps import bad_request, get_ctx

router = APIRouter(tags=["alerts"])


def _alerts(ctx: AppContext):
    alerts = ctx.service("alerts")
    if alerts is None:
        raise bad_request("Alerts service isn't running", 503)
    return alerts


@router.post("/alerts/test")
async def test_alert(ctx: AppContext = Depends(get_ctx)):
    return await _alerts(ctx).test()


@router.get("/alerts/history")
async def history(ctx: AppContext = Depends(get_ctx)):
    alerts = ctx.service("alerts")
    return {"alerts": list(alerts.history) if alerts else []}


def _phone(ctx: AppContext) -> dict:
    """Settings -> Alerts -> Phone alerts. The topic is shown in full here only, so it can be copied into the app."""
    k = ctx.keys.keys
    s = ctx.config.settings.alerts
    alerts = ctx.service("alerts")
    return {"enabled": s.ntfy_enabled, "server": s.ntfy_server, "default_server": DEFAULT_SERVER,
            "topic": k.ntfy_topic if k.has_ntfy else "", "has_topic": k.has_ntfy,
            "topic_invalid": bool(k.ntfy_topic) and not k.has_ntfy,
            "last_error": getattr(getattr(alerts, "ntfy", None), "last_error", "")}


@router.get("/alerts/ntfy")
async def phone_alerts(ctx: AppContext = Depends(get_ctx)):
    return _phone(ctx)


@router.post("/alerts/ntfy/topic")
async def create_topic(ctx: AppContext = Depends(get_ctx)):
    """Make a new random topic and save it in the .env file (it replaces the old one)."""
    ctx.keys.update({"NTFY_TOPIC": new_topic()})
    ctx.bus.publish("keys_changed", {})
    for svc in list(ctx.services.values()):
        hook = getattr(svc, "on_keys_changed", None)
        if hook is not None:
            await hook()
    return _phone(ctx)


@router.post("/alerts/ntfy/test")
async def test_phone(ctx: AppContext = Depends(get_ctx)):
    if not ctx.keys.keys.has_ntfy:
        raise bad_request("Create your topic first (Create my topic).")
    ok, why = await _alerts(ctx).test_phone()
    return {"ok": ok, "detail": why}
