"""Model rate card used to estimate cost per request.

Prices are USD per 1M tokens. Vendor prices change often, so BLACK BOX does
not ship guesses for real vendors: register your own rates with
``set_price`` or the ``BLACKBOX_PRICES`` env var (JSON:
``{"model": [input_per_1m, output_per_1m]}``). Unknown models get
``cost_usd = None`` ("unpriced") rather than an invented number.

The only built-in entry is the demo's fake model, priced with an explicit,
made-up *demo rate card* so the cost charts have something real to sum.
"""

from __future__ import annotations

import json
import os

DEMO_MODEL = "fake-llm-1"

_PRICES: dict[str, tuple[float, float]] = {
    # Demo rate card for the deterministic fake model - NOT a real vendor price.
    DEMO_MODEL: (0.50, 1.50),
}


def _load_env() -> None:
    raw = os.environ.get("BLACKBOX_PRICES")
    if not raw:
        return
    for model, (inp, out) in json.loads(raw).items():
        _PRICES[model] = (float(inp), float(out))


_load_env()


def set_price(model: str, input_per_1m: float, output_per_1m: float) -> None:
    _PRICES[model] = (float(input_per_1m), float(output_per_1m))


def get_price(model: str | None) -> tuple[float, float] | None:
    return _PRICES.get(model) if model else None


def estimate_cost(model: str | None, input_tokens: int | None, output_tokens: int | None) -> float | None:
    """cost = in_tokens / 1e6 * in_price + out_tokens / 1e6 * out_price, or None if unpriced."""
    price = get_price(model)
    if price is None or input_tokens is None or output_tokens is None:
        return None
    return input_tokens / 1_000_000 * price[0] + output_tokens / 1_000_000 * price[1]
