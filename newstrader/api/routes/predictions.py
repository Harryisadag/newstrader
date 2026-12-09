"""Prediction markets (PAPER ONLY). Orders go to your Alpaca paper account (never live) or the built-in prediction
paper desk; every order goes through the risk checks first."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Body, Depends, Query

from ...context import AppContext
from ...predictions.models import DataError
from ...predictions.orders import OrderRejected
from ...predictions.service import Refused
from ..deps import bad_request, get_ctx

router = APIRouter(tags=["predictions"])


def _svc(ctx: AppContext):
    svc = ctx.service("predictions")
    if svc is None:
        raise bad_request("Prediction markets aren't running", 503)
    return svc


def _refused(exc: Exception):
    detail = str(exc)
    verdict = getattr(exc, "verdict", None)
    if verdict is not None:
        return bad_request({"message": detail, "checks": verdict.as_dict()["checks"]}, 409)
    return bad_request(detail, 409)


@router.get("/predictions")
async def predictions_overview(ctx: AppContext = Depends(get_ctx)):
    """Everything the Predictions (paper) tab opens with: status, the paper account, positions, orders, settled
    history, signals, the watchlist and the categories."""
    try:
        return await _svc(ctx).overview()
    except (DataError, OrderRejected) as exc:
        raise bad_request(str(exc), 502) from exc


@router.get("/predictions/events")
async def predictions_events(category: str = Query("", max_length=60), q: str = Query("", max_length=100),
                             limit: int = Query(100, ge=1, le=500), ctx: AppContext = Depends(get_ctx)):
    svc = _svc(ctx)
    return {"events": svc.index.event_rows(category, q, limit), "index": svc.index.summary()}


@router.get("/predictions/events/{event_ticker}")
async def predictions_event(event_ticker: str, ctx: AppContext = Depends(get_ctx)):
    svc = _svc(ctx)
    markets = svc.index.event_markets(event_ticker.upper())
    if not markets:
        raise bad_request("No open markets for that event (refresh the list)", 404)
    ev = svc.index.events.get(event_ticker.upper()) or {}
    return {"event": {"event_ticker": event_ticker.upper(), "title": ev.get("title") or markets[0].event_title,
                      "sub_title": ev.get("sub_title", ""), "category": ev.get("category") or markets[0].category},
            "markets": [m.as_dict() for m in markets]}


@router.get("/predictions/markets/{ticker}")
async def predictions_market(ticker: str, ctx: AppContext = Depends(get_ctx)):
    """The market card: full rules, fresh quote, order book top, news about it, Polymarket's similar question."""
    try:
        return await _svc(ctx).market_card(ticker)
    except Refused as exc:
        raise bad_request(str(exc), 400) from exc
    except DataError as exc:
        raise bad_request(f"Couldn't load that market from Kalshi: {exc}", 502) from exc


@router.post("/predictions/refresh")
async def predictions_refresh(ctx: AppContext = Depends(get_ctx)):
    try:
        return await _svc(ctx).refresh_now()
    except RuntimeError as exc:
        raise bad_request(str(exc), 409) from exc


@router.post("/predictions/preview")
async def predictions_preview(body: dict = Body(default={}), ctx: AppContext = Depends(get_ctx)):
    """What an order would cost and win, and every check it would face (nothing is sent)."""
    try:
        return await _svc(ctx).preview(body)
    except (DataError, OrderRejected) as exc:
        return {"ok": False, "reason": str(exc), "checks": [], "ticket": None}


@router.post("/predictions/orders")
async def predictions_order(body: dict = Body(default={}), ctx: AppContext = Depends(get_ctx)):
    """Place a PAPER order from the ticket (limit orders only)."""
    try:
        return await _svc(ctx).place(body)
    except OrderRejected as exc:
        raise _refused(exc) from exc
    except DataError as exc:
        raise bad_request(str(exc), 502) from exc


@router.delete("/predictions/orders/{order_id}")
async def predictions_cancel(order_id: str, ctx: AppContext = Depends(get_ctx)):
    try:
        await _svc(ctx).cancel(order_id)
    except OrderRejected as exc:
        raise _refused(exc) from exc
    except DataError as exc:
        raise bad_request(str(exc), 502) from exc
    return {"ok": True}


@router.post("/predictions/positions/{ticker}/sell")
async def predictions_sell(ticker: str, body: dict = Body(default={}), ctx: AppContext = Depends(get_ctx)):
    """Sell to close (all of it at the best bid unless you say otherwise)."""
    try:
        return await _svc(ctx).sell(ticker, body.get("qty"), body.get("limit_price"),
                                    body.get("time_in_force", "day"))
    except OrderRejected as exc:
        raise _refused(exc) from exc
    except DataError as exc:
        raise bad_request(str(exc), 502) from exc


@router.get("/predictions/signals")
async def predictions_signals(kind: str = Query("signal", pattern="^(signal|reading|all)$"),
                              limit: int = Query(60, ge=1, le=500), ctx: AppContext = Depends(get_ctx)):
    return {"signals": _svc(ctx).signals(kind, limit)}


@router.post("/predictions/signals/{signal_id}/approve")
async def predictions_approve(signal_id: int, ctx: AppContext = Depends(get_ctx)):
    """Place the signal's paper order (through every hard limit)."""
    try:
        return await _svc(ctx).approve(signal_id)
    except OrderRejected as exc:
        raise _refused(exc) from exc
    except DataError as exc:
        raise bad_request(str(exc), 502) from exc


@router.post("/predictions/signals/{signal_id}/dismiss")
async def predictions_dismiss(signal_id: int, ctx: AppContext = Depends(get_ctx)):
    try:
        _svc(ctx).dismiss(signal_id)
    except OrderRejected as exc:
        raise _refused(exc) from exc
    return {"ok": True}


@router.get("/predictions/scoreboard")
async def predictions_scoreboard(ctx: AppContext = Depends(get_ctx)):
    """Is the AI better than the crowd? Brier scores, calibration, hit rate, P/L by category."""
    return await asyncio.to_thread(_svc(ctx).scoreboard)


@router.get("/predictions/news")
async def predictions_news(limit: int = Query(30, ge=1, le=200), ticker: str = Query("", max_length=100),
                           ctx: AppContext = Depends(get_ctx)):
    """The latest stories with the markets they may move (or the stories about one market)."""
    return {"news": _svc(ctx).news_matches(limit, ticker.upper())}


@router.get("/predictions/watchlist")
async def predictions_watchlist(ctx: AppContext = Depends(get_ctx)):
    return {"watchlist": _svc(ctx).watchlist()}


@router.post("/predictions/watchlist/{ticker}")
async def predictions_watch(ticker: str, ctx: AppContext = Depends(get_ctx)):
    try:
        _svc(ctx).watch(ticker, True)
    except OrderRejected as exc:
        raise _refused(exc) from exc
    return {"ok": True}


@router.delete("/predictions/watchlist/{ticker}")
async def predictions_unwatch(ticker: str, ctx: AppContext = Depends(get_ctx)):
    try:
        _svc(ctx).watch(ticker, False)
    except OrderRejected as exc:
        raise _refused(exc) from exc
    return {"ok": True}


@router.post("/predictions/reset")
async def predictions_reset(body: dict = Body(default={}), ctx: AppContext = Depends(get_ctx)):
    """Start the built-in prediction paper desk over (needs the word RESET)."""
    try:
        return await asyncio.to_thread(_svc(ctx).reset_desk, str(body.get("phrase", "")))
    except PermissionError as exc:
        raise bad_request(str(exc), 403) from exc
    except OrderRejected as exc:
        raise _refused(exc) from exc
