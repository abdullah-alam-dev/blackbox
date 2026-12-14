<div align="center">

[![BLACK BOX — grand animated flight-recorder hero: glowing orange recorder core, rotating radar sweep, blinking REC, traces streaming in as light pulses, timeline scrubber](docs/readme/hero-blackbox.svg)](https://abdullah-alam-dev.github.io/blackbox/)

# 🛩 BLACK BOX

### The flight recorder for AI apps

**Planes have black boxes. AI apps don't — until now.**

> *"SSO is included on every paid plan, including Pro [2]."*
> The citation looked real. BLACK BOX proved no retrieved chunk supported it — **33% best coverage** — and traced the failure to the exact prompt that lost its grounding rule.

[![CI](https://github.com/abdullah-alam-dev/blackbox/actions/workflows/ci.yml/badge.svg)](https://github.com/abdullah-alam-dev/blackbox/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/live_demo-open_in_browser-00c853?style=for-the-badge)](https://abdullah-alam-dev.github.io/blackbox/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-80_passing-brightgreen?style=flat-square)](#-the-proof-measured-not-claimed)

| 🧪 Tests | 🎯 Golden evals | ✅ Answer accuracy | 🔍 Faithfulness | 📎 Citation coverage | 🗂 Traces recorded | 🚩 Flagged |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **80** | **60** | **93.9%** | **100%** | **100%** | **168** | **21** |

![Animated proof strip: 80 tests, 60 golden evals, 93.9% accuracy, 100% faithfulness, 100% citation coverage, 168 traces](docs/readme/proof-strip.svg)

### ▶ [**Open the live demo → abdullah-alam-dev.github.io/blackbox**](https://abdullah-alam-dev.github.io/blackbox/)

*Runs entirely in your browser (Python via Pyodide). No server. No sign-up. No API key.*

[🎬 Hallucination caught](#-the-seeded-hallucination-in-5-lines) · [🚀 First 60 seconds](#-your-first-60-seconds) · [🖼 Gallery](#-gallery) · [🧭 How it works](#-how-it-works) · [📊 The proof](#-the-proof-measured-not-claimed) · [⚡ Quickstart](#-quickstart) · [🏗 Architecture](#-architecture--repo-map) · [⚠ Limitations](#-honest-limitations) · [🗺 Roadmap](#-roadmap)

![BLACK BOX dashboard — recorded traces, flagged answers, latency and cost](docs/screenshots/dashboard.png)

</div>

![Animated recorder-tape divider](docs/readme/divider-tape.svg)

## 🎬 The seeded hallucination, in 5 lines

![Animated story: customer asks about SSO, app answers with a fabricated citation, BLACK BOX flags NO SUPPORTING CHUNK at 33% coverage, replay finds the lost grounding rule, 1.4.0 fixes it and the gate blocks regression with exit 1](docs/readme/hallucination-caught.svg)

1. A customer asks the demo app (release **1.3.0**): *"Is SSO available on the Pro plan?"*
2. It answers *"SSO is included on every paid plan, including Pro [2]."* — citation looks real, so a citation check passes.
3. BLACK BOX checks every passage the model saw: **NO SUPPORTING CHUNK**, best coverage **33%**. The citation is fabricated.
4. Release **1.4.0** restores the grounding rule; flagged answers fall **21 of 88 (23.9%) → 0 of 60**.
5. The golden set guards the fix forever: loose prompt returns → `blackbox gate` **fails, exit 1** (−14.3 accuracy, −12.9 faithfulness).

---

## 🚀 Your first 60 seconds

When an LLM app gives a wrong answer, nobody can replay what happened. BLACK BOX records every request end to end — prompt, retrieved chunks, reranker order, model, tokens, latency, cost, answer, citations — then lets you replay any bad answer step by step and shows the exact chunk behind every claim, flagging in red the claims that have none.

**Try the seeded hallucination:**

1. A customer asks the demo app (release **1.3.0**): *"Is SSO available on the Pro plan?"*
2. It answers *"SSO is included on every paid plan, including Pro [2]."* and cites a real passage, so a citation check passes.
3. BLACK BOX checks the claim against every passage the model saw and finds no support (best coverage **33%**). The claim turns red: **NO SUPPORTING CHUNK — the citation is fabricated.** The replay shows the prompt had lost its grounding rule.
4. Release **1.4.0** restores a grounded prompt, adds a freshness-aware reranker, and keeps archived docs out of the prompt. Flagged answers drop from **21 of 88 (23.9%)** to **0 of 60**.
5. The golden set now guards the fix. Re-introduce the loose prompt and `blackbox gate` **fails with exit 1** (answer accuracy **−14.3 pts**, faithfulness **−12.9 pts**) — and so does CI.

![Animated claim check: the seeded SSO claim flashes red — no supporting chunk, 33% best coverage — then turns green at 100% faithfulness in release 1.4.0; the gate fails with exit 1 if the loose prompt returns](docs/readme/claim-flag-to-green.svg)

![Replay of the seeded hallucination](docs/screenshots/replay-hallucination.png)

**The second failure mode is subtler:** *"How much does the Pro plan cost?"* gets **$49** on 1.3.0. The claim is *supported* — but the replay traces it to `price-list-2023#0`, an **archived** price list that lexical retrieval ranked first. A "supported" verdict only means a chunk backs the claim; the archived badge tells you the source itself was stale.

![Replay of the stale-chunk answer](docs/screenshots/replay-stale-chunk.png)

### What you get

| | Capability |
|---|---|
| 🪶 **Tracer SDK** | `@trace` and `with trace(...)` — one import, one line to enable. Stdlib-only, stores to SQLite. |
| ⏪ **Replay** | retrieve → rerank → prompt → generate → answer, with rank movements, the full prompt, raw model output, and deterministic re-execution. |
| ❓ **"Why did it say that?"** | A deterministic claim ↔ chunk support check. **No LLM grades the LLM.** |
| 🚦 **Golden evals + regression gate** | `blackbox eval` prints a scorecard; `blackbox gate` exits non-zero on any regression, in GitHub Actions on every push. |
| 🔑 **Works with no API key** | A deterministic fake LLM and a 33-document corpus power the demo; any OpenAI-compatible endpoint (Gemini included) plugs in behind the same interface. |

---

## 🖼 Gallery

| Dashboard — every request on tape | Replay — the fabricated citation, caught | Replay — the stale archived chunk |
|:---:|:---:|:---:|
| ![Dashboard](docs/screenshots/dashboard.png) | ![Hallucination replay](docs/screenshots/replay-hallucination.png) | ![Stale-chunk replay](docs/screenshots/replay-stale-chunk.png) |
| 168 traces · 21 flagged · latency & cost | NO SUPPORTING CHUNK · 33% coverage | $49 from archived `price-list-2023` vs current $59 |

![Animated recorder-tape divider](docs/readme/divider-tape.svg)

## 🧭 How it works

![Animated timeline replay scrubber lighting retrieve, rerank, prompt, generate and answer spans in sequence](docs/readme/replay-scrubber.svg)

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

Every span is recorded as it happens, so replay is not a reconstruction — it is the flight data itself. When an answer and its chunks are present, claim ↔ chunk analysis runs automatically at the end of the trace: a claim is supported when ≥70% of its content terms (stemmed) appear in one chunk sentence or an adjacent sentence pair, all its numbers appear there, and its negation agrees.

### SDK in 5 lines

```python
import blackbox
blackbox.enable("traces.db")                                    # one line; or set $BLACKBOX_DB

@blackbox.trace                                                  # records inputs, output, latency, errors
def ask(question):
    with blackbox.span("retrieve"): chunks = search(question); blackbox.record_chunks("retrieved", chunks)
    blackbox.record(model="my-model", prompt=prompt, input_tokens=812, output_tokens=64, answer=text)
    return text
```

- Chunks can be dicts or objects with `id`/`text`/`score` (plus optional `doc_id`, `title`); extra keys are kept. Stages: `retrieved`, `reranked`, `prompt`.
- A nested `trace` inside a trace becomes a span; `async def` functions work too.
- Cost is estimated from tokens via `blackbox.pricing.set_price(model, in_per_1M, out_per_1M)` or `BLACKBOX_PRICES`. Unknown models are reported as *unpriced*, never invented.
- With recording off, every call is a no-op. Storage errors are logged and counted, never raised into your app.

---

![Animated recorder-tape divider](docs/readme/divider-tape.svg)

## 📊 The proof, measured not claimed

### Golden evals and the regression gate

```bash
blackbox eval                              # scorecard for the demo app (release 1.4.0 config)
blackbox gate                              # exit 0: every metric >= evals/baseline.json
blackbox gate --set prompt=v1              # planted prompt regression    -> exit 1
blackbox gate --set retriever=bm25 --set rerank=false --set exclude_archived=false   # planted retriever regression -> exit 1
blackbox baseline                          # accept the current scorecard as the new baseline
blackbox eval --target mypkg.module:factory --golden my.jsonl   # evaluate your own app
blackbox show <trace-id> --db blackbox.db  # print a recorded trace as a timeline
```

The golden set (`evals/golden.jsonl`) has **60 cases**: 49 answerable questions and 11 that must be refused. Every expected fact is checked verbatim against its source doc by a test. Real scorecard for the shipped config (fingerprint `e575b0c98a7e302c` on every run):

```
  answer_accuracy      93.9%  [###################.]  46/49 answerable cases correct
  refusal_accuracy     93.3%  [###################.]  56/60 refuse/answer decisions right
  faithfulness        100.0%  [####################]  53/53 claims supported by a retrieved chunk
  citation_coverage   100.0%  [####################]  53/53 claims carry a valid citation

cases passed: 54/60   fingerprint: e575b0c98a7e302c
```

| Run (all real, recorded in the dashboard) | Answer acc. | Refusal acc. | Faithfulness | Citation cov. | Cases | Gate |
|---|---:|---:|---:|---:|---:|---|
| Release 1.3.0 (the hallucinating release) | 77.5% | 83.3% | 86.9% | 100.0% | 39/60 | fails |
| **Release 1.4.0 (baseline)** | **93.9%** | **93.3%** | **100.0%** | **100.0%** | **54/60** | **baseline** |
| Planted regression: loose v1 prompt | 79.6% | 83.3% | 87.1% | 100.0% | 40/60 | **fails, exit 1** (−14.3 acc., −12.9 faith.) |
| Planted regression: BM25-only retrieval | 91.8% | 93.3% | 100.0% | 100.0% | 53/60 | **fails** (accuracy) |

> **Honest takeaway:** the six failing golden cases are left in on purpose. The set was written after the demo app was tuned on a separate dev set and was not tuned against afterwards — these are the app's real misses (a refused answerable question, two incomplete answers, three answers that should have been refused), not a curated 100%.

### Recorded demo week — 168 traces, 21 flagged

| | All | 1.3.0 | 1.4.0 |
|---|---:|---:|---:|
| Requests | **168** | 96 | 72 |
| Flagged answers | **21** (14.2%) | 21 (23.9%) | **0** (0.0%) |
| Faithfulness | 87.3% | 77.2% | **100.0%** |
| Refusal rate | 10.3% | 6.4% | 15.5% |
| Errors (injected provider timeouts) | 3 (1.8%) | 2 | 1 |
| Cost per request (demo rate card) | $0.000085 | $0.000077 | $0.000096 |
| Total cost | $0.014297 | $0.007357 | $0.006940 |
| Latency p50 / p95 | 102.3 / 211.6 ms | 100.1 / 158.1 ms | 107.8 / 284.2 ms |

Everything except latency is deterministic and identical on every seed; latency is real wall-clock time and depends on the machine.

### Measured tracer overhead

`python scripts/bench_overhead.py` — Python 3.14.5, Windows laptop, median of 2,000 calls of a 3-span, 3-chunk request:

| Mode | Median per call | Overhead |
|---|---:|---:|
| Untraced function | 11.7 µs | — |
| Decorated, recording disabled | 11.9 µs | +0.2 µs |
| Recording to SQLite, no analysis | 1,242.6 µs | +1.23 ms |
| Recording + faithfulness analysis | 1,751.3 µs | +1.74 ms |

The cost is dominated by the synchronous SQLite commit (WAL, `synchronous=NORMAL`) — negligible next to a real LLM call, but not zero. An async writer is on the roadmap.

### Verification

- ✅ `pytest`: **80 passed**, from a fresh clone and fresh venv installed only from `requirements.txt`, on Python 3.14.5 and 3.11.18.
- ✅ `blackbox gate` exits 0 on the shipped config; exits **1** with `--set prompt=v1` and with BM25-only retriever settings. CI asserts the prompt case on every push.
- ✅ GitHub Actions runs tests + gate checks on Python 3.11, 3.12, 3.13, 3.14 on every push; on `master` it builds the static site, smoke-tests it, and deploys to `gh-pages`.
- ✅ The live site passes `scripts/e2e_live.py` in real Chrome with **zero console, page, or network errors**, desktop and 375 px: boot, overview, charts, ask, flagged-trace replay with byte-identical re-execution, in-browser golden eval (54/60, exit 0), planted regression (exit 1), persistence across reload, and reset.
- ✅ Golden scorecards are reproducible exactly — identical fingerprints across runs, Python versions, and seeded dashboard eval runs.

### Metrics, defined precisely

| Metric | Definition |
|---|---|
| Latency p50 / p95 | Linear-interpolation percentile over end-to-end latency (numpy's default); `[10,20,30,40]` → p50 = 25, p95 = 38.5, checked by a unit test. |
| Cost / request | `in_tokens/1e6 × in_price + out_tokens/1e6 × out_price`, averaged. Token-less requests cost $0; unpriced models are excluded and counted. |
| Citation coverage | Claims citing ≥1 passage really provided to the model ÷ all claims (micro-average). |
| Faithfulness | Supported claims ÷ all claims (≥70% stemmed content-term coverage in one sentence or adjacent pair, all numbers present, negation agrees). |
| Flagged rate | Answered requests with ≥1 unsupported claim. |
| Refusal / failure rate | Refused ÷ completed; (errors + flagged) ÷ all requests. |
| Answer / refusal accuracy | Answerable cases with every `must_include` and no `must_not_include`; cases where refused == `must_refuse`. |

### What is real, and what is simulated

**Real:** every trace is a real execution of the instrumented RAG app; latencies are measured, tokens counted, claim analysis and scorecards come from actual runs, gate verdicts are real exit codes.

**Simulated, and labelled as such:** timestamps spread over a fixed week (2026-12-06 to 12, UTC); FakeLLM network delay (seeded ~35–110 ms, 6% tail of 150–350 ms); three injected provider timeouts; a made-up demo rate card ($0.50 / $1.50 per 1M tokens — no real vendor prices shipped). The FakeLLM is an extractive stand-in, not a language model: it follows the grounding and refusal instructions and holds six topic-level stale "beliefs" that leak, with a fabricated citation, when the grounding instruction is dropped — a controlled way to make real failure modes reproducible.

---

## ⚡ Quickstart

```bash
pip install -r requirements.txt      # Python 3.11+; also installs the `blackbox` command
uvicorn app:app                      # → http://localhost:8000
```

On first start the app seeds a simulated week of demo traffic (**168 requests**, ~20 s) into `blackbox.db`, and the dashboard fills up live. Use the **Ask** box to send your own questions through either release, and **Re-execute** to prove a trace replays byte for byte.

### Live demo architecture (GitHub Pages, in-browser Python)

The [live link](https://abdullah-alam-dev.github.io/blackbox/) is the same dashboard with no server behind it: [Pyodide](https://pyodide.org) (CPython → WebAssembly, v314.0.8 via jsDelivr) runs this repo's Python in your tab, calling `web.handle(method, path, body)` instead of `fetch`. `router.py` holds the endpoint logic shared by `app.py` (FastAPI) and `web.py` (browser).

| | `uvicorn app:app` (server) | Live demo (browser) |
|---|---|---|
| Demo data | Seeded on first start (~20 s) | **Pre-seeded at build time**, shipped as `demo.db` |
| FakeLLM delay | Slept, then measured | **Skipped** (browser can't block-sleep); answers, scores, and fingerprint `e575b0c98a7e302c` are identical |
| Providers | FakeLLM, or any OpenAI-compatible / Gemini | **FakeLLM only** (no network sockets in the browser runtime) |
| Storage | SQLite file (WAL) | SQLite on Pyodide IDBFS (IndexedDB); traces survive reload, **Reset demo data** restores the shipped DB |

First load shows real progress (engine download, sqlite3, demo data) and takes ~13–15 s, mostly the engine. CI builds the site with `scripts/build_site.py`, smoke-tests the exact shipped files with FastAPI made unimportable (168 traces, flagged SSO claim, byte-identical re-execution, fingerprint, planted regression exiting 1, reset), and deploys only if every check passes.

### Using a real model (optional)

```bash
export BLACKBOX_PROVIDER=openai OPENAI_API_KEY=... BLACKBOX_MODEL=<model>   # OPENAI_BASE_URL for Ollama/vLLM/etc.
export BLACKBOX_PROVIDER=gemini GEMINI_API_KEY=... BLACKBOX_MODEL=<model>   # Gemini's OpenAI-compatible endpoint
uvicorn app:app
```

The provider (`OpenAICompatibleLLM`, stdlib `urllib`, temperature 0) is tested against a local stub server. No key is needed to run anything in this repo.

---

## 🏗 Architecture & repo map

```
blackbox/   tracer.py (SDK) · store.py (SQLite) · faithfulness.py · metrics.py
            replay.py · evals.py · cli.py · pricing.py · text.py
demo/       docs/ (33 docs, 3 archived) · retrieval.py · providers.py · rag.py
            traffic.py (dev set) · seed.py
evals/      golden.jsonl (60 cases) · baseline.json
router.py   framework-free API logic
app.py      FastAPI server            web.py  browser (Pyodide) entry point
static/     index.html — one page, vanilla JS, hand-drawn SVG charts
tests/      80 pytest tests
scripts/    bench_overhead.py · build_site.py · e2e_live.py (Playwright, real Chrome)
.github/    workflows/ci.yml — tests + gate on 3.11–3.14, then Pages deploy
docs/       screenshots/ — dashboard, hallucination replay, stale-chunk replay
```

Design choices worth noticing: the SDK, evals, and CLI are **stdlib-only** (`dependencies = []` in `pyproject.toml`; FastAPI/uvicorn are an optional dashboard extra); one shared `router.py` means the server and the in-browser build can never drift apart; and the faithfulness checker is deterministic by design, so a gate verdict is reproducible to the byte.

---

![Animated recorder-tape divider](docs/readme/divider-tape.svg)

## ⚠ Honest limitations

- **The faithfulness check is lexical.** It catches changed numbers, flipped negations, and invented facts. A correct paraphrase can be flagged; a claim copying a chunk's words while subtly changing meaning can pass. It is a deterministic tripwire, not semantic entailment.
- **Demo scores flatter the checker.** 100% faithfulness/citation coverage on 1.4.0 comes from an extractive fake model that copies and cites sentences; a real LLM will score lower on the same checks.
- **Citation coverage never moves in the demo** (the fake model always cites), so that gate check is exercised only by unit tests, never by a demo regression.
- **Golden-set gaps:** removing *only* the reranker or *only* the archived-doc filter does not regress the 60 cases — each covers for the other. A real suite needs more stale-doc cases.
- **Same-author corpus:** the golden set and the fictional "Lumen" corpus share an author. Leakage guards are tested (`tests/test_leakage.py`), but it is not an independent benchmark.
- **Single process:** one SQLite connection behind a lock, no auth, polling instead of push — built for a team's staging box, not multi-tenant production.
- **Approximate fake tokens:** the fake provider estimates tokens by regex heuristic; real providers report exact usage, recorded as-is.
- **Development history, disclosed:** after the first golden run, a unit test exposed a FakeLLM term-weighting bug; the fix left the fingerprint unchanged (`e575b0c98a7e302c` before and after). An intermediate wrong version scored 91.8% and was not kept.

---

## 🗺 Roadmap

- Async/batched trace writer to take the SQLite commit off the request path
- OpenTelemetry export (GenAI semantic conventions)
- Optional NLI-based entailment checker alongside the lexical one, with the deterministic check staying the gate's source of truth
- Per-case diff view between two eval runs in the dashboard
- Shareable single-file HTML trace report

---

## 📄 License

MIT — see [LICENSE](LICENSE).

<div align="center">

### ✈ Every AI app deserves a black box. Now it can have one — [try it live](https://abdullah-alam-dev.github.io/blackbox/).

</div>
