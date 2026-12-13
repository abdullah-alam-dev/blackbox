import pytest

from blackbox import metrics as M
from blackbox import pricing


def test_percentile_hand_checked():
    data = [10, 20, 30, 40]
    assert M.percentile(data, 50) == 25.0        # rank 1.5 -> 20 + 0.5*10
    assert M.percentile(data, 95) == pytest.approx(38.5)  # rank 2.85 -> 30 + 0.85*10
    assert M.percentile(data, 0) == 10 and M.percentile(data, 100) == 40


def test_percentile_unsorted_and_edge_cases():
    assert M.percentile([5, 1, 3], 50) == 3
    assert M.percentile([7], 95) == 7
    assert M.percentile([], 50) is None
    with pytest.raises(ValueError):
        M.percentile([1], 101)


def test_percentile_matches_hand_computed_p95_of_twenty():
    data = list(range(1, 21))  # rank = 0.95*19 = 18.05 -> 19 + 0.05*(20-19)
    assert M.percentile(data, 95) == pytest.approx(19.05)


def test_cost_math():
    # demo rate card: $0.50 / 1M input, $1.50 / 1M output
    assert pricing.estimate_cost("fake-llm-1", 1_000_000, 0) == pytest.approx(0.50)
    assert pricing.estimate_cost("fake-llm-1", 120, 14) == pytest.approx(120 * 0.5e-6 + 14 * 1.5e-6)
    assert pricing.estimate_cost("unknown-model", 10, 10) is None


def test_set_price_registers_custom_model():
    pricing.set_price("my-model", 2.0, 8.0)
    assert pricing.estimate_cost("my-model", 1000, 500) == pytest.approx(0.002 + 0.004)


ROWS = [
    {"started_at": 0, "latency_ms": 100, "status": "ok", "refused": 0, "model": "m", "cost_usd": 0.002,
     "n_claims": 2, "n_supported": 2, "n_unsupported": 0, "n_cited": 2, "app_version": "1"},
    {"started_at": 10, "latency_ms": 200, "status": "ok", "refused": 0, "model": "m", "cost_usd": 0.004,
     "n_claims": 2, "n_supported": 1, "n_unsupported": 1, "n_cited": 1, "app_version": "1"},
    {"started_at": 20, "latency_ms": 300, "status": "ok", "refused": 1, "model": None, "cost_usd": None,
     "n_claims": 0, "n_supported": 0, "n_unsupported": 0, "n_cited": 0, "app_version": "1"},
    {"started_at": 86_400, "latency_ms": 400, "status": "error", "refused": 0, "model": None, "cost_usd": None,
     "n_claims": None, "n_supported": None, "n_unsupported": None, "n_cited": None, "app_version": "2"},
]


def test_summarize_hand_checked():
    s = M.summarize(ROWS)
    assert s["requests"] == 4 and s["errors"] == 1 and s["refused"] == 1 and s["answered"] == 2
    assert s["latency_p50_ms"] == 250.0
    assert s["latency_p95_ms"] == pytest.approx(385.0)  # rank 2.85 -> 300 + 0.85*100
    assert s["total_cost_usd"] == pytest.approx(0.006)
    assert s["cost_per_request_usd"] == pytest.approx(0.0015)  # (0.002+0.004+0+0)/4
    assert s["citation_coverage"] == pytest.approx(3 / 4)
    assert s["faithfulness"] == pytest.approx(3 / 4)
    assert s["refusal_rate"] == pytest.approx(1 / 3)
    assert s["error_rate"] == 0.25 and s["flagged_rate"] == 0.5 and s["failure_rate"] == 0.5


def test_unpriced_model_is_excluded_not_zeroed():
    rows = [{"latency_ms": 1, "status": "ok", "model": "mystery", "cost_usd": None, "started_at": 0}]
    s = M.summarize(rows)
    assert s["unpriced_requests"] == 1 and s["cost_per_request_usd"] is None


def test_timeseries_buckets_by_utc_day():
    days = M.timeseries(ROWS)
    assert [d["day"] for d in days] == ["1970-01-01", "1970-01-02"]
    assert days[0]["requests"] == 3 and days[1]["errors"] == 1 and days[1]["versions"] == ["2"]


def test_stage_latency():
    out = M.stage_latency([{"name": "a", "latency_ms": 1}, {"name": "a", "latency_ms": 3}, {"name": "b", "latency_ms": 5}])
    assert out["a"] == {"p50": 2.0, "p95": pytest.approx(2.9), "count": 2} and out["b"]["p95"] == 5
