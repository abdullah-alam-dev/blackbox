# BLACK BOX — the flight recorder for AI apps

**▶ Live demo: https://abdullah-alam-dev.github.io/blackbox/**. It runs entirely in your browser (Python via Pyodide), with no server and no sign-up.

**Planes have black boxes. AI apps don't.** When an LLM app gives a wrong answer, nobody can replay what happened.
BLACK BOX records every LLM request end to end (prompt, retrieved chunks, reranker order, model, tokens, latency, cost, answer and citations).
It lets you replay any bad answer step by step and shows the exact chunk behind every claim, flagging in red the claims that have none.
It also runs a golden evaluation set in CI and blocks any release whose metrics drop below the baseline.

![BLACK BOX dashboard](docs/screenshots/dashboard.png)

* **Tracer SDK**: `@trace` and `with trace(...)`. One import, one line to enable. The SDK uses only the Python standard library and stores to SQLite.
* **Replay**: retrieve → rerank → prompt → generate → answer, with rank movements, the full prompt, the raw model output and deterministic re-execution.
* **"Why did it say that?"**: a deterministic claim ↔ chunk support check. No LLM grades the LLM.
* **Golden evals and regression gate**: `blackbox eval` prints a scorecard. `blackbox gate` exits non-zero on any regression and runs in GitHub Actions on every push.
* **Works with no API key**: a deterministic fake LLM and a 33-document corpus power the demo. Any OpenAI-compatible endpoint, Gemini included, plugs in behind the same interface.

## The seeded hallucination, in 5 lines

1. A customer asks the demo app (release **1.3.0**): *"Is SSO available on the Pro plan?"*
2. It answers *"SSO is included on every paid plan, including Pro [2]."* and cites a real passage, so a citation check passes.
3. BLACK BOX checks the claim against every passage the model saw and finds no support (best coverage 33%). The claim turns red: **NO SUPPORTING CHUNK — the citation is fabricated.** The replay shows the prompt had lost its grounding rule.
4. Release **1.4.0** restores a grounded prompt, adds a freshness-aware reranker and keeps archived docs out of the prompt. Flagged answers in the recorded traffic drop from **21 of 88 (23.9%)** to **0 of 60**.
5. The golden set now guards the fix. Re-introduce the loose prompt and `blackbox gate` fails (answer accuracy −14.3 pts, faithfulness −12.9 pts), and so does CI.

![Replay of the seeded hallucination](docs/screenshots/replay-hallucination.png)

The second failure mode is also in the demo: *"How much does the Pro plan cost?"* gets **$49** on 1.3.0. The claim is *supported*, but the replay traces it to `price-list-2023#0`, an **archived** price list. Without a reranker, lexical retrieval ranked it first.
A "supported" verdict only means a chunk backs the claim. The archived badge on that chunk is what tells you the source itself was stale.

![Replay of the stale-chunk answer](docs/screenshots/replay-stale-chunk.png)

## How it works

```mermaid
flowchart LR
    Q[User question] --> R[retrieve<br/>BM25 + TF-IDF]
    R --> RR[rerank<br/>coverage · title · freshness]
    RR --> P[build prompt<br/>top passages]
    P --> G[generate<br/>FakeLLM or OpenAI-compatible]
    G --> E[enforce citations]
    E --> A[Answer + citations]

    subgraph SDK["blackbox tracer (one decorator)"]
      direction TB
      S[(SQLite<br/>traces · spans · chunks)]
    end
    R -. span + chunks .-> S
    RR -. span + rerank order .-> S
    P -. prompt .-> S
    G -. model · tokens · latency · cost .-> S
    A -. answer → claim/chunk analysis .-> S

    S --> D[Dashboard + replay<br/>FastAPI + one HTML page]
    GS[Golden set<br/>60 cases] --> EV[blackbox eval / gate]
    EV -->|exit 1 on regression| CI[GitHub Actions]
```

## Quickstart

```bash
pip install -r requirements.txt      # Python 3.11+; also installs the `blackbox` command
uvicorn app:app                      # → http://localhost:8000
```

On first start the app seeds a simulated week of demo traffic (168 requests, about 20 s) into `blackbox.db`, and the dashboard fills up live as the requests run.
Use the **Ask** box to send your own questions through either release, and **Re-execute** to prove a trace replays byte for byte.

## Live demo (GitHub Pages, in-browser Python)

The live link is the same dashboard, but there's no server behind it. GitHub Pages serves static files, and [Pyodide](https://pyodide.org) (CPython compiled to WebAssembly, v314.0.8 from the jsDelivr CDN) runs this repo's Python in your tab.
The page calls `web.handle(method, path, body)` instead of `fetch`. `router.py` holds the endpoint logic, and both `app.py` (FastAPI) and `web.py` (browser) use it.

| | `uvicorn app:app` (server) | live demo (browser) |
|---|---|---|
| demo data | seeded on first start in a background thread (~20 s) | **pre-seeded at build time** and shipped as `demo.db`. The browser has no threads, so nothing is seeded on page load. |
| FakeLLM network delay | slept, then measured | **skipped**, because the browser can't block-sleep. Delay never changes answer text, so answers, scores and the golden fingerprint `e575b0c98a7e302c` are identical. |
| LLM providers | FakeLLM, or any OpenAI-compatible endpoint / Gemini | **FakeLLM only**. The real providers need network sockets, which the browser runtime doesn't have. |
| storage | SQLite file (WAL) | SQLite file on Pyodide's IDBFS (IndexedDB), synced after every write. Your traces and eval runs survive a reload; **Reset demo data** restores the shipped database. |

On first load you'll see real progress: downloading the engine, loading sqlite3, loading the demo data, ready. That takes about 13–15 s, mostly the engine download. If the CDN can't be reached, the page says so and offers **Retry**.
Seeded latency on the live site was measured on the GitHub Actions build machine, so it differs from the local numbers below. Every other number is deterministic and identical.

How the site gets built and checked:
* CI (`.github/workflows/ci.yml`) runs on every push to `master`. First the tests and gate checks; then `python scripts/build_site.py` builds the site. If those checks pass, CI deploys it to the `gh-pages` branch.
* The build seeds the DB and zips the Python sources. It then smoke-tests the exact shipped files with FastAPI made unimportable, the way the browser runs them: 168 traces, the flagged SSO claim, byte-identical re-execution, golden fingerprint, a planted regression exiting 1, and reset. The build fails if any of these is off.
* `scripts/e2e_live.py` plays the live site in real Chrome through Playwright, on a desktop viewport and at 375 px. It loads the overview and charts, asks a question, replays a flagged trace, runs evals, and checks that data persists across a reload. It fails on any console, page or network error.

## SDK in 5 lines

```python
import blackbox
blackbox.enable("traces.db")                                    # one line; or set $BLACKBOX_DB

@blackbox.trace                                                  # records inputs, output, latency, errors
def ask(question):
    with blackbox.span("retrieve"): chunks = search(question); blackbox.record_chunks("retrieved", chunks)
    blackbox.record(model="my-model", prompt=prompt, input_tokens=812, output_tokens=64, answer=text)
    return text
```

* Chunks can be dicts or objects with `id`/`text`/`score` (plus optional `doc_id`, `title`). Extra keys are kept. Stages are `retrieved`, `reranked` and `prompt`.
* A nested `trace` inside a trace becomes a span. `async def` functions work too.
* Cost is estimated from tokens with `blackbox.pricing.set_price(model, in_per_1M, out_per_1M)` or `BLACKBOX_PRICES`. Unknown models are reported as *unpriced*, never invented.
* With recording off, every call is a no-op. Storage errors are logged and counted, never raised into your app.
* When an answer and chunks are present, the claim ↔ chunk analysis runs automatically at the end of the trace.

**Measured overhead** (`python scripts/bench_overhead.py`, Python 3.14.5, Windows laptop, median of 2,000 calls of a 3-span, 3-chunk request):

| mode | median per call | overhead |
|---|---|---|
| untraced function | 11.7 µs | — |
| decorated, recording disabled | 11.9 µs | +0.2 µs |
| recording to SQLite, no analysis | 1,242.6 µs | +1.23 ms |
| recording + faithfulness analysis | 1,751.3 µs | +1.74 ms |

The cost is dominated by the synchronous SQLite commit (WAL, `synchronous=NORMAL`). That is negligible next to a real LLM call, but it is not zero. An async writer is on the roadmap.

## Golden evals and the regression gate

```bash
blackbox eval                              # scorecard for the demo app (release 1.4.0 config)
blackbox gate                              # exit 0: every metric >= evals/baseline.json
blackbox gate --set prompt=v1              # planted prompt regression    -> exit 1
blackbox gate --set retriever=bm25 --set rerank=false --set exclude_archived=false   # planted retriever regression -> exit 1
blackbox baseline                          # accept the current scorecard as the new baseline
blackbox eval --target mypkg.module:factory --golden my.jsonl   # evaluate your own app
blackbox show <trace-id> --db blackbox.db  # print a recorded trace as a timeline
```

The golden set (`evals/golden.jsonl`) has **60 cases**: 49 answerable questions and 11 that must be refused. Every expected fact is checked verbatim against its source doc by a test.
Real scorecard for the shipped config (`blackbox eval`; fingerprint `e575b0c98a7e302c` on every run):

```
  answer_accuracy      93.9%  [###################.]  46/49 answerable cases correct
  refusal_accuracy     93.3%  [###################.]  56/60 refuse/answer decisions right
  faithfulness        100.0%  [####################]  53/53 claims supported by a retrieved chunk
  citation_coverage   100.0%  [####################]  53/53 claims carry a valid citation

cases passed: 54/60   fingerprint: e575b0c98a7e302c
failing cases (6):
  - a08: How long does it take for a refund to reach my card?  -> refused an answerable question
  - a33: Which payment methods does Lumen accept?  -> missing ['credit cards']
  - a39: Which second factors does Lumen support for 2FA?  -> missing ['authenticator apps', 'hardware security keys']
  - r02: Does Lumen offer an on-premises deployment?  -> should have refused
  - r09: What discount do students get?  -> should have refused
  - r10: Which programming language is the Lumen backend written in?  -> should have refused
```

The six failures are left in on purpose. The golden set was written after the demo app was tuned on a separate dev set (`demo/traffic.py`), and it was not tuned against afterwards. These are the app's honest misses.

| run (all real, recorded in the dashboard) | answer acc. | refusal acc. | faithfulness | citation cov. | cases passed | gate |
|---|---|---|---|---|---|---|
| release 1.3.0 (the hallucinating release) | 77.5% | 83.3% | 86.9% | 100.0% | 39/60 | fails |
| **release 1.4.0 (baseline)** | **93.9%** | **93.3%** | **100.0%** | **100.0%** | **54/60** | baseline |
| planted regression: loose v1 prompt | 79.6% | 83.3% | 87.1% | 100.0% | 40/60 | **fails** (3 metrics, 14 cases newly failing) |
| planted regression: BM25-only retrieval | 91.8% | 93.3% | 100.0% | 100.0% | 53/60 | **fails** (accuracy, a01 newly failing) |

## Metrics explained

| metric | definition |
|---|---|
| latency p50 / p95 | linear-interpolation percentile over end-to-end request latency, the same as numpy's default. `[10,20,30,40]` gives p50 = 25 and p95 = 38.5 (a unit test checks this). |
| cost / request | `in_tokens/1e6 × in_price + out_tokens/1e6 × out_price`, averaged over requests. Requests that never got tokens from a model (relevance-gate refusals, failed calls) cost $0. Models without a price are excluded and counted as *unpriced*. |
| citation coverage | claims that cite at least one passage, all of them really provided to the model, divided by all claims (micro-average) |
| faithfulness | claims supported by a provided chunk divided by all claims. A claim is supported when ≥70% of its content terms (stemmed) appear in one chunk sentence or an adjacent sentence pair, all its numbers appear there, and its negation agrees. |
| flagged rate | answered requests with at least one unsupported claim |
| refusal rate | refused requests divided by requests that completed |
| failure rate | (errors + flagged answers) divided by all requests |
| answer accuracy (eval) | answerable golden cases answered with every `must_include` string and no `must_not_include` string |
| refusal accuracy (eval) | golden cases where refused == `must_refuse` |

**Recorded demo week** (fresh seed, this machine; values from `/api/summary`):

| | all | 1.3.0 | 1.4.0 |
|---|---|---|---|
| requests | 168 | 96 | 72 |
| flagged answers | 21 (14.2%) | 21 (23.9%) | 0 (0.0%) |
| faithfulness | 87.3% | 77.2% | 100.0% |
| refusal rate | 10.3% | 6.4% | 15.5% |
| errors (injected provider timeouts) | 3 (1.8%) | 2 | 1 |
| cost per request (demo rate card) | $0.000085 | $0.000077 | $0.000096 |
| total cost | $0.014297 | $0.007357 | $0.006940 |
| latency p50 / p95 | 102.3 / 211.6 ms | 100.1 / 158.1 ms | 107.8 / 284.2 ms |

Everything in that table except latency is deterministic and comes out identical on every seed. Latency is real wall-clock time and depends on the machine.

## What is real and what is simulated

* **Real:** every trace is a real execution of the instrumented RAG app. Latencies are measured by the tracer, tokens are counted, the claim analysis and every eval scorecard come from actual runs, and the gate verdicts are real exit codes.
* **Simulated, and labelled as such:**
  * **Timestamps.** The seeded traffic is spread over a fixed week (2026-12-06 to 12, UTC) so the charts have a timeline.
  * **Network latency.** The FakeLLM sleeps a seeded, deterministic delay of about 35–110 ms, plus a 6% tail of 150–350 ms. The tracer measures that sleep like any other latency.
  * **Provider timeouts.** Three timeouts are injected on fixed call numbers.
  * **Prices.** The demo model is priced with a made-up *demo rate card* ($0.50 / $1.50 per 1M tokens). No real vendor prices are shipped.
* **The FakeLLM** is an extractive stand-in, not a language model. It picks the context sentences that best cover the question and cites them. It follows two prompt instructions (grounding and refusal) and holds six topic-level stale "beliefs" (`demo/providers.py`). Drop the grounding instruction and those beliefs leak into answers with a fabricated citation. That is a controlled way to make real failure modes reproducible.

## Using a real model (optional)

```bash
export BLACKBOX_PROVIDER=openai OPENAI_API_KEY=... BLACKBOX_MODEL=<model>   # OPENAI_BASE_URL for Ollama/vLLM/other compatible servers
export BLACKBOX_PROVIDER=gemini GEMINI_API_KEY=... BLACKBOX_MODEL=<model>   # Gemini's OpenAI-compatible endpoint
uvicorn app:app
```

The provider (`OpenAICompatibleLLM`, stdlib `urllib`, temperature 0) is covered by tests against a local stub server. No key is needed to run anything in this repo.

## Project layout

```
blackbox/   tracer.py (SDK) · store.py (SQLite) · faithfulness.py · metrics.py · replay.py · evals.py · cli.py · pricing.py · text.py
demo/       docs/ (33 docs, 3 archived) · retrieval.py · providers.py · rag.py · traffic.py (dev set) · seed.py
evals/      golden.jsonl (60 cases) · baseline.json
router.py   framework-free API logic    app.py  FastAPI server      web.py  browser (Pyodide) entry point
static/index.html  one page, vanilla JS, hand-drawn SVG charts; server mode or static mode
tests/      80 pytest tests             .github/workflows/ci.yml  (tests + gate on 3.11-3.14, then deploy)
scripts/    bench_overhead.py · build_site.py (static site + smoke test) · e2e_live.py (Playwright, real Chrome)
```

## Verification

* `pytest`: **80 passed**, from a fresh clone and a fresh venv installed only from `requirements.txt`, on Python 3.14.5 and on Python 3.11.18.
* `blackbox gate` exits 0 on this commit. It exits 1 with `--set prompt=v1` and with the BM25-only retriever settings. CI asserts the prompt case on every push.
* GitHub Actions runs tests plus gate checks on Python 3.11, 3.12, 3.13 and 3.14 on every push. On `master` it then builds the static site, smoke-tests it and deploys it to `gh-pages`; the deploy commits are made by `github-actions[bot]`.
* The live site passes `scripts/e2e_live.py` in Chrome with **zero console, page or network errors**, on a desktop viewport and at 375 px. Covered: boot, overview, charts, ask, flagged-trace replay with byte-identical re-execution, an in-browser golden eval (`e575b0c98a7e302c`, 54/60, exit 0), a planted regression eval (exit 1), persistence across reload, and reset.
* Golden scorecards are reproducible exactly: identical fingerprints across runs, Python versions and the dashboard's seeded eval runs.

## Limitations (honest)

* **The faithfulness check is lexical.** It catches changed numbers, flipped negations and invented facts. A correct paraphrase with different wording can be flagged, and a claim that copies a chunk's words while changing its meaning in subtler ways can pass. It is a deterministic tripwire, not semantic entailment.
* **Demo scores flatter the checker.** 100% faithfulness and citation coverage on 1.4.0 come from an extractive fake model that copies and cites sentences. A real LLM will score lower on the same checks.
* **Citation coverage never moves in the demo.** The fake model always cites, so the gate's citation-coverage check is exercised only by unit tests, never by a demo regression.
* **The golden set has gaps.** Removing *only* the reranker, or *only* the archived-doc filter, does not regress it, because each covers for the other on these 60 cases. A real suite needs more stale-doc cases.
* **The golden set and the corpus were written by the same author** (fictional company "Lumen"). Leakage guards are tested (`tests/test_leakage.py`): no golden question is in the dev set or the demo code, and stale beliefs are topic-level. They are still not an independent benchmark.
* **Development history.** After the first golden run, a unit test exposed a FakeLLM term-weighting bug on single-passage prompts. The fix left the golden fingerprint unchanged (`e575b0c98a7e302c`, before and after). An intermediate, wrong version scored 91.8% accuracy and was not kept.
* **Single process.** One SQLite connection behind a lock, no auth, and polling instead of push. It is built for a team's staging box, not multi-tenant production.
* **Approximate tokens.** The fake provider estimates tokens with a regex heuristic. Real providers report exact usage, which is recorded as-is.

## Roadmap

* Async/batched trace writer to take the SQLite commit off the request path
* OpenTelemetry export (GenAI semantic conventions)
* Optional NLI-based entailment checker alongside the lexical one, with the deterministic check staying the gate's source of truth
* Per-case diff view between two eval runs in the dashboard
* Shareable single-file HTML trace report

## License

MIT, see [LICENSE](LICENSE).
