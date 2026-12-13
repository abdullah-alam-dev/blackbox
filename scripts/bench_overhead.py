"""Measure BLACK BOX SDK overhead per request. Usage: python scripts/bench_overhead.py [N]

Compares the same tiny RAG-shaped function (3 spans, 3 recorded chunks, an answer)
untraced vs traced to a fresh SQLite file, and reports per-call medians.
"""

from __future__ import annotations

import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import blackbox  # noqa: E402

CHUNKS = [{"id": f"doc#{i}", "title": "Doc", "text": "Lumen refunds annual subscriptions within 30 days of purchase.",
           "score": 1 - i / 10} for i in range(3)]
ANSWER = "Lumen refunds annual subscriptions within 30 days of purchase [1]."


def work() -> str:
    with blackbox.span("retrieve"):
        blackbox.record_chunks("retrieved", CHUNKS)
    with blackbox.span("rerank"):
        blackbox.record_chunks("reranked", CHUNKS)
    with blackbox.span("generate"):
        blackbox.record_chunks("prompt", CHUNKS)
        blackbox.record(model="fake-llm-1", prompt="p", input_tokens=120, output_tokens=14, answer=ANSWER)
    return ANSWER


traced = blackbox.trace("ask")(work)


def per_call_us(fn, n: int) -> float:
    samples = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(samples)


def main(n: int = 2000) -> None:
    blackbox.disable()
    base = per_call_us(work, n)
    off = per_call_us(traced, n)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        blackbox.enable(str(Path(d) / "bench.db"))
        per_call_us(traced, 50)  # warm-up
        on = per_call_us(traced, n)
        blackbox.get_tracer().store.close()
        blackbox.enable(str(Path(d) / "bench2.db"), analyze=False)
        per_call_us(traced, 50)
        on_noanalysis = per_call_us(traced, n)
        blackbox.get_tracer().store.close()
        blackbox.disable()
    print(f"python {sys.version.split()[0]} on {sys.platform}, n={n}, medians per call")
    print(f"  untraced function                      {base:9.1f} us")
    print(f"  decorated, recording disabled          {off:9.1f} us  (+{off - base:.1f} us)")
    print(f"  recording to SQLite, no analysis       {on_noanalysis:9.1f} us  (+{on_noanalysis - base:.1f} us)")
    print(f"  recording + faithfulness analysis      {on:9.1f} us  (+{on - base:.1f} us)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
