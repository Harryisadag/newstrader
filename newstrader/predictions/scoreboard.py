"""Is the AI better than the crowd? (pure functions over pm_signals rows)

Every Pro AI reading keeps the market's price at that moment. When the market resolves (YES = 1, NO = 0, or Kalshi's
value for a scalar result) both forecasts get a Brier score: (forecast - outcome) squared, 0 is perfect, 0.25 is
what always saying 50% scores, lower is better. The AI only earns automatic paper trading after 30 resolved signals
with a lower (better) average Brier score than the market's.
"""

from __future__ import annotations

from collections import defaultdict

from .orders import FEE

AUTO_MIN_RESOLVED = 30
BUCKETS = 10


def brier(forecast: float, outcome: float) -> float:
    return round((float(forecast) - float(outcome)) ** 2, 6)


def side_won(side: str | None, outcome: float) -> bool | None:
    if side not in ("yes", "no"):
        return None
    return outcome >= 0.5 if side == "yes" else outcome < 0.5


def one_contract_pnl(row: dict) -> float | None:
    """What buying 1 contract of the signal's side at the ask (plus the fee) and holding to the end made."""
    o, side = row.get("outcome_value"), row.get("side")
    price = row.get("yes_ask") if side == "yes" else row.get("no_ask") if side == "no" else None
    if o is None or price is None:
        return None
    paid = (o if side == "yes" else 1 - o)
    return round(paid - price - FEE, 4)


def calibration(rows: list[dict], key: str) -> list[dict]:
    """10 buckets by forecast: how many, the average forecast, and how often YES actually happened."""
    buckets: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for r in rows:
        p = r.get(key)
        if p is None:
            continue
        b = min(BUCKETS - 1, int(float(p) * BUCKETS))
        buckets[b].append((float(p), float(r["outcome_value"])))
    out = []
    for b in range(BUCKETS):
        items = buckets.get(b, [])
        out.append({"bucket": f"{b * 10}-{b * 10 + 10}%", "count": len(items),
                    "avg_forecast": round(sum(p for p, _ in items) / len(items), 4) if items else None,
                    "actual": round(sum(o for _, o in items) / len(items), 4) if items else None})
    return out


def summarize(rows: list[dict]) -> dict:
    """The scoreboard for a list of readings / signals (only resolved ones count)."""
    done = [r for r in rows if r.get("status") == "resolved" and r.get("outcome_value") is not None
            and r.get("ai_prob") is not None and r.get("market_prob") is not None]
    n = len(done)
    out: dict = {"resolved": n, "open": sum(1 for r in rows if r.get("status") == "open"),
                 "brier_ai": None, "brier_market": None, "ai_better": None, "hit_rate": None, "hits": 0,
                 "pnl_per_contract": None, "by_category": [], "calibration_ai": calibration(done, "ai_prob"),
                 "calibration_market": calibration(done, "market_prob")}
    if not n:
        return out
    ai = sum(brier(r["ai_prob"], r["outcome_value"]) for r in done) / n
    mk = sum(brier(r["market_prob"], r["outcome_value"]) for r in done) / n
    wins = [side_won(r.get("side"), r["outcome_value"]) for r in done]
    judged = [w for w in wins if w is not None]
    pnls = [p for p in (one_contract_pnl(r) for r in done) if p is not None]
    cats: dict[str, list[dict]] = defaultdict(list)
    for r in done:
        cats[r.get("category") or "Other"].append(r)
    out.update(brier_ai=round(ai, 4), brier_market=round(mk, 4), ai_better=ai < mk,
               hits=sum(judged), hit_rate=round(sum(judged) / len(judged), 4) if judged else None,
               pnl_per_contract=round(sum(pnls), 2) if pnls else None)
    out["by_category"] = sorted(({
        "category": c, "resolved": len(items),
        "brier_ai": round(sum(brier(r["ai_prob"], r["outcome_value"]) for r in items) / len(items), 4),
        "brier_market": round(sum(brier(r["market_prob"], r["outcome_value"]) for r in items) / len(items), 4),
        "pnl_per_contract": round(sum(p for p in (one_contract_pnl(r) for r in items) if p is not None), 2),
    } for c, items in cats.items()), key=lambda d: -d["resolved"])
    return out


def auto_unlocked(signals: dict) -> tuple[bool, str]:
    """(unlocked, why) from summarize() over the resolved SIGNALS."""
    n = signals.get("resolved") or 0
    if n < AUTO_MIN_RESOLVED:
        return False, (f"Automatic paper trading unlocks after {AUTO_MIN_RESOLVED} resolved signals where the AI beat "
                       f"the market - {n} so far.")
    if not signals.get("ai_better"):
        return False, (f"After {n} resolved signals the AI's Brier score ({signals['brier_ai']:.3f}) isn't better "
                       f"than the market's ({signals['brier_market']:.3f}), so automatic paper trading stays locked.")
    return True, (f"Unlocked: over {n} resolved signals the AI's Brier score ({signals['brier_ai']:.3f}) beat the "
                  f"market's ({signals['brier_market']:.3f}).")


def realized_by_category(rows: list[dict]) -> list[dict]:
    """Paper P/L by category from settled positions and sales: rows with category, pnl."""
    cats: dict[str, dict] = {}
    for r in rows:
        c = r.get("category") or "Other"
        d = cats.setdefault(c, {"category": c, "pnl": 0.0, "count": 0, "won": 0})
        d["pnl"] = round(d["pnl"] + float(r.get("pnl") or 0), 2)
        d["count"] += 1
        d["won"] += int(float(r.get("pnl") or 0) > 0)
    return sorted(cats.values(), key=lambda d: -d["count"])
