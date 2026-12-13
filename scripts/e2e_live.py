"""Drive the static dashboard in real Chrome and fail on any console, page or network error.

    pip install playwright        # uses your installed Chrome (channel="chrome"); no browser download
    python scripts/e2e_live.py https://<user>.github.io/blackbox/ [--shots DIR]

Plays the whole demo: overview + charts, ask a question, open and replay a flagged trace,
re-execute it, run golden evals (baseline passes, planted regression fails), reload and confirm
the new data persisted (IndexedDB), reset the demo data, and check a 375 px wide phone layout.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

FINGERPRINT = "e575b0c98a7e302c"
BOOT_TIMEOUT_MS = 180_000


def watch(page: Page, problems: list[str]) -> None:
    page.on("console", lambda m: m.type == "error" and problems.append(f"console error: {m.text}"))
    page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
    page.on("requestfailed", lambda r: problems.append(f"request failed: {r.url} ({r.failure})"))
    page.on("response", lambda r: r.status >= 400 and problems.append(f"HTTP {r.status}: {r.url}"))


def wait_ready(page: Page) -> float:
    t0 = time.time()
    page.wait_for_selector("#staticBanner.on", timeout=BOOT_TIMEOUT_MS)
    page.wait_for_function("document.querySelectorAll('#charts svg polyline').length >= 6", timeout=30_000)
    page.wait_for_selector("#rows .row", timeout=30_000)
    return time.time() - t0


def kpi(page: Page, label: str) -> str:
    return page.locator(".kpi", has=page.locator(".l", has_text=label)).locator(".v").inner_text()


def eval_rows(page: Page) -> int:
    return page.locator("#evals tr").count() - 1  # minus header


def run_eval(page: Page, run: str) -> dict:
    page.select_option("#evalRun", run)
    page.evaluate("document.querySelector('#evalOut').removeAttribute('data-fingerprint')")
    page.click("#evalBtn")
    page.wait_for_selector("#evalOut[data-fingerprint]", timeout=120_000)
    out = page.locator("#evalOut")
    return {"fingerprint": out.get_attribute("data-fingerprint"), "exit": int(out.get_attribute("data-exit")),
            "text": out.inner_text()}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--shots", default=None, help="directory for screenshots")
    ap.add_argument("--headed", action="store_true")
    args = ap.parse_args()
    shots = Path(args.shots) if args.shots else None
    if shots:
        shots.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    report: dict = {"url": args.url}

    def check(name: str, ok: bool, detail: object = "") -> None:
        report[name] = {"ok": bool(ok), "detail": detail}
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            problems.append(f"check failed: {name}: {detail}")

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=not args.headed)

        # ---------------------------------------------------------------- desktop
        ctx = browser.new_context(viewport={"width": 1480, "height": 1000})
        page = ctx.new_page()
        watch(page, problems)
        page.goto(args.url, wait_until="domcontentloaded")
        page.wait_for_selector("#boot.on", timeout=30_000)
        steps_seen = page.locator("#bootSteps li").all_inner_texts()
        boot_s = wait_ready(page)
        build = page.evaluate("window.BLACKBOX_STATIC.build")
        check("boot", True, f"engine + sqlite3 + demo data ready in {boot_s:.1f}s, build {build}; steps: "
                            + " | ".join(s.split("\n")[0] for s in steps_seen))
        requests0 = kpi(page, "Requests")
        check("overview loads", requests0 == "168" and eval_rows(page) == 4,
              f"Requests={requests0}, p50={kpi(page, 'Latency p50')}, p95={kpi(page, 'Latency p95')}, "
              f"flagged={kpi(page, 'Flagged answers')}, eval runs={eval_rows(page)}")
        n_lines = page.locator("#charts svg polyline").count()
        check("charts render", n_lines >= 7, f"{page.locator('#charts svg').count()} charts, {n_lines} series lines")
        if shots:
            page.screenshot(path=str(shots / "live-overview.png"))

        # ask a question (release 1.3.0 hallucinates on this one)
        page.wait_for_selector("#askq")
        page.fill("#askq", "Is SSO available on the Pro plan?")
        page.select_option("#askp", "v1")
        page.click("#askb")
        page.wait_for_function("document.querySelector('#replay h2')?.textContent === 'Is SSO available on the Pro plan?'"
                               " && document.querySelector('.kpi .v')?.textContent === '169'", timeout=30_000)
        bad = page.locator(".claim.bad").first.inner_text()
        check("ask a question", "NO SUPPORTING CHUNK" in bad and kpi(page, "Requests") == "169",
              bad.splitlines()[0])

        # open and replay a flagged trace from the list
        page.click("#status button[data-v='flagged']")
        page.wait_for_function("[...document.querySelectorAll('#rows .row .pill')].every(p => p.classList.contains('bad'))")
        page.locator("#rows .row").nth(3).click()
        page.wait_for_selector(".claim.bad")
        title = page.locator("#replay h2").inner_text()
        timeline = page.locator(".tl .ev .h b").all_inner_texts()
        page.click("#reexec")
        page.wait_for_selector("#reexecOut .pill", timeout=30_000)
        replay_txt = page.locator("#reexecOut").inner_text()
        check("open + replay flagged trace", "byte-identical" in replay_txt and "GENERATE" in [t.upper() for t in timeline],
              f"{title!r}: timeline {' -> '.join(timeline)}; re-execution: {replay_txt}")
        if shots:
            page.evaluate("window.scrollTo(0, document.querySelector('.main').offsetTop)")
            page.screenshot(path=str(shots / "live-replay.png"))

        # run evals: the shipped config must pass with the golden fingerprint, a planted regression must fail
        ok_run = run_eval(page, "baseline")
        check("run eval (baseline)", ok_run["fingerprint"] == FINGERPRINT and ok_run["exit"] == 0, ok_run["text"])
        bad_run = run_eval(page, "regress-prompt")
        check("run eval (planted regression)", bad_run["exit"] == 1, bad_run["text"])
        check("eval runs recorded", eval_rows(page) == 6, f"{eval_rows(page)} rows in the eval table")

        # reload: new trace + eval runs must survive (IndexedDB)
        page.reload(wait_until="domcontentloaded")
        wait_ready(page)
        page.wait_for_function("document.querySelector('.kpi .v')?.textContent === '169'", timeout=30_000)
        check("data persists across reload", kpi(page, "Requests") == "169" and eval_rows(page) == 6,
              f"Requests={kpi(page, 'Requests')}, eval runs={eval_rows(page)}")

        # reset restores the shipped database (and that persists too)
        page.click("#resetBtn")
        page.wait_for_function("document.querySelector('.kpi .v')?.textContent === '168'", timeout=30_000)
        page.reload(wait_until="domcontentloaded")
        wait_ready(page)
        check("reset demo data", kpi(page, "Requests") == "168" and eval_rows(page) == 4,
              f"after reset + reload: Requests={kpi(page, 'Requests')}, eval runs={eval_rows(page)}")
        ctx.close()

        # ------------------------------------------------------------------ phone
        mctx = browser.new_context(viewport={"width": 375, "height": 812}, device_scale_factor=2, is_mobile=True,
                                   has_touch=True)
        m = mctx.new_page()
        watch(m, problems)
        m.goto(args.url, wait_until="domcontentloaded")
        wait_ready(m)
        widths = m.evaluate("[document.documentElement.scrollWidth, document.documentElement.clientWidth]")
        overflow = m.evaluate("""[...document.querySelectorAll('body *')].filter(e => {
            const r = e.getBoundingClientRect(); return r.width > 0 && r.right > document.documentElement.clientWidth + 1
              && !e.closest('table.ch, .evals table, pre, .rows, .tip, .sr');
          }).slice(0, 5).map(e => e.tagName + '.' + e.className)""")
        if shots:
            m.screenshot(path=str(shots / "live-mobile-375.png"), full_page=False)
        check("375 px layout", widths[0] <= 375 and not overflow, f"scrollWidth={widths[0]} clientWidth={widths[1]}, "
                                                                  f"overflowing elements: {overflow or 'none'}")
        mctx.close()
        browser.close()

    report["problems"] = problems
    print(json.dumps({"errors": problems}, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
