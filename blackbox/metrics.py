"""Aggregate metrics over recorded traces. Pure functions, hand-checkable."""

from __future__ import annotations

import math
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence


def percentile(values: Sequence[float], p: float) -> float | None:
    """Linear-interpolation percentile (same definition as numpy's default).

    rank = p/100 * (n-1); result interpolates between the two closest ranks.
    Example: [10, 20, 30, 40] -> p50 = 25.0, p95 = 38.5.
    """
    if not 0 <= p <= 100:
        raise ValueError("p must be in [0, 100]")
    data = sorted(v for v in values if v is not None)
    if not data:
        return None
    rank = p / 100 * (len(data) - 1)
    lo, hi = math.floor(rank), math.ceil(rank)
    return data[lo] + (data[hi] - data[lo]) * (rank - lo)


def request_cost(row: dict[str, Any]) -> float | None:
    """Recorded cost; $0 when no model produced tokens (gated refusal, failed call); None if unpriced."""
    if row.get("cost_usd") is not None:
        return row["cost_usd"]
    if row.get("model") is None:
        return 0.0
    return None


def _mean(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """KPIs for a set of trace rows (dicts as returned by Store.rows()).

    - latency p50/p95: over all requests (ms)
    - cost_per_request: mean over priced requests (requests that never got tokens
      from a model count as $0; a model without a price is "unpriced" and excluded)
    - citation_coverage: cited claims / all claims, over answered requests (micro-average)
    - faithfulness: supported claims / all claims (micro-average)
    - refusal_rate: refused / non-error requests
    - error_rate: requests that raised / all requests
    - flagged_rate: answered requests with >= 1 unsupported claim / answered requests
    - failure_rate: (errors + flagged) / all requests
    """
    n = len(rows)
    errors = [r for r in rows if r.get("status") == "error"]
    ok = [r for r in rows if r.get("status") != "error"]
    refused = [r for r in ok if r.get("refused")]
    answered = [r for r in ok if not r.get("refused")]
    claims = sum(r.get("n_claims") or 0 for r in answered)
    cited = sum(r.get("n_cited") or 0 for r in answered)
    unsupported = sum(r.get("n_unsupported") or 0 for r in answered)
    flagged = [r for r in answered if (r.get("n_unsupported") or 0) > 0]
    costs = [c for c in (request_cost(r) for r in rows) if c is not None]
    latencies = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    return {
        "requests": n,
        "errors": len(errors),
        "refused": len(refused),
        "answered": len(answered),
        "flagged": len(flagged),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "cost_per_request_usd": _mean(costs),
        "total_cost_usd": sum(costs) if costs else 0.0,
        "unpriced_requests": n - len(costs),
        "citation_coverage": _rate(cited, claims),
        "faithfulness": _rate(claims - unsupported, claims),
        "refusal_rate": _rate(len(refused), len(ok)),
        "error_rate": _rate(len(errors), n),
        "flagged_rate": _rate(len(flagged), len(answered)),
        "failure_rate": _rate(len(errors) + len(flagged), n),
    }


def stage_latency(spans: Sequence[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    """p50/p95 per span name, e.g. {'retrieve': {'p50': .., 'p95': ..}}."""
    by_name: dict[str, list[float]] = {}
    for s in spans:
        by_name.setdefault(s["name"], []).append(s["latency_ms"])
    return {
        name: {"p50": percentile(v, 50), "p95": percentile(v, 95), "count": len(v)}
        for name, v in sorted(by_name.items())
    }


def day_key(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def timeseries(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per-UTC-day summaries, oldest first. Each entry = summarize(day rows) + day + versions."""
    buckets: "OrderedDict[str, list[dict[str, Any]]]" = OrderedDict()
    for r in sorted(rows, key=lambda r: r["started_at"]):
        buckets.setdefault(day_key(r["started_at"]), []).append(r)
    out = []
    for day, rs in buckets.items():
        s = summarize(rs)
        s["day"] = day
        s["versions"] = sorted({r.get("app_version") or "unversioned" for r in rs})
        out.append(s)
    return out
