"""Build the static GitHub Pages site: python scripts/build_site.py [--out site] [--fast]

Produces
  site/index.html   the dashboard, switched to static mode (Pyodide instead of fetch)
  site/py.zip       the Python sources the browser runs (blackbox/, demo/, router.py, web.py, evals/)
  site/demo.db      the pre-seeded demo database (a simulated week, seeded here so the page doesn't)
  site/build.json   build metadata (commit, counts, golden fingerprint)

then smoke-tests the shipped artifacts exactly as the browser will use them (web.py against a
copy of demo.db, without FastAPI importable) and exits non-zero if anything is off.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/"
PY_SOURCES = ["router.py", "web.py", "blackbox/*.py", "demo/*.py", "demo/docs/*.md",
              "evals/golden.jsonl", "evals/baseline.json"]


def _commit() -> str:
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "local"


def build_db(path: Path, simulate_latency: bool) -> dict:
    from blackbox import disable
    from blackbox.store import Store
    from demo.seed import seed

    store = Store(str(path))
    summary = seed(store, simulate_latency=simulate_latency, reset=True)
    disable()
    store.close()
    con = sqlite3.connect(path)  # ship a single self-contained file (no WAL side files)
    con.execute("PRAGMA journal_mode=DELETE")
    con.execute("VACUUM")
    con.close()
    for side in ("-wal", "-shm"):
        Path(str(path) + side).unlink(missing_ok=True)
    return summary


def build_zip(path: Path) -> list[str]:
    names = []
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for pattern in PY_SOURCES:
            for f in sorted(ROOT.glob(pattern)):
                name = f.relative_to(ROOT).as_posix()
                zf.write(f, name)
                names.append(name)
    return names


def build_html(out: Path, build: dict) -> None:
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    config = json.dumps({"build": build["commit"][:12], "pyodide": PYODIDE_URL})
    marker = "</head>"
    assert html.count(marker) == 1
    html = html.replace(marker, f"<script>window.BLACKBOX_STATIC = {config};</script>\n{marker}")
    out.write_text(html, encoding="utf-8")


SMOKE = r"""
import json, shutil, sys, tempfile
from pathlib import Path
sys.modules["fastapi"] = None   # the browser has no FastAPI/pydantic: prove we never import them
sys.modules["pydantic"] = None
site, src = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(src))
import web

tmp = Path(tempfile.mkdtemp())
db = tmp / "blackbox.db"
shutil.copyfile(site / "demo.db", db)
h = web.start(str(db))
call = lambda m, p, b=None: json.loads(web.handle(m, p, json.dumps(b) if b is not None else None))
out = {"health": h}
assert h["traces"] == 168 and h["mode"] == "static", h
s = call("GET", "/api/summary")
assert s["status"] == 200 and s["body"]["by_version"]["1.3.0"]["flagged"] == 21 and s["body"]["by_version"]["1.4.0"]["flagged"] == 0
flagged = call("GET", "/api/traces?status=flagged&q=SSO%20available&limit=1")["body"][0]
d = call("GET", "/api/traces/" + flagged["id"])["body"]
bad = [c for c in d["claims"] if not c["supported"]]
assert bad and bad[0]["text"] == "SSO is included on every paid plan, including Pro.", bad
assert call("POST", "/api/traces/%s/reexecute" % flagged["id"])["body"]["identical"] is True
a = call("POST", "/api/ask", {"question": "Is SSO available on the Pro plan?", "preset": "v2"})
assert a["status"] == 200 and "Enterprise" in a["body"]["answer"], a
assert call("GET", "/api/health")["body"]["traces"] == 169
assert call("GET", "/api/traces?status=bogus")["status"] == 422
assert call("POST", "/api/ask", {"question": ""})["status"] == 422
assert call("GET", "/api/traces/nope")["status"] == 404
base = json.loads((src / "evals" / "baseline.json").read_text())
ev = call("POST", "/api/evals/run", {"run": "baseline"})["body"]
assert ev["fingerprint"] == base["fingerprint"] and ev["exit_code"] == 0, ev
reg = call("POST", "/api/evals/run", {"run": "regress-prompt"})["body"]
assert reg["exit_code"] == 1, reg
assert len(call("GET", "/api/evals")["body"]) == 6
web.reset(str(site / "demo.db"), str(db))
assert call("GET", "/api/health")["body"]["traces"] == 168
out.update(eval_fingerprint=ev["fingerprint"], eval_counts=ev["counts"], regression_exit=reg["exit_code"])
print(json.dumps(out))
"""


def smoke(site: Path) -> dict:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        with zipfile.ZipFile(site / "py.zip") as zf:
            zf.extractall(d)  # run the zipped sources, not the working tree
        res = subprocess.run([sys.executable, "-c", SMOKE, str(site), d], capture_output=True, text=True,
                             cwd=d)
        if res.returncode != 0:
            sys.stderr.write(res.stdout + res.stderr)
            raise SystemExit("smoke test of the static build FAILED")
        return json.loads(res.stdout.strip().splitlines()[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="site")
    ap.add_argument("--fast", action="store_true", help="seed without the FakeLLM's simulated latency")
    args = ap.parse_args()
    out = (ROOT / args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    t0 = time.time()
    seeded = build_db(out / "demo.db", simulate_latency=not args.fast)
    files = build_zip(out / "py.zip")
    build = {"commit": _commit(), "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "pyodide": PYODIDE_URL, "traces": seeded["traces"], "python_files": len(files)}
    build_html(out / "index.html", build)
    (out / ".nojekyll").write_text("", encoding="utf-8")
    result = smoke(out)
    build["smoke"] = {"golden_fingerprint": result["eval_fingerprint"], "cases_passed": result["eval_counts"]["passed"],
                      "planted_regression_exit": result["regression_exit"]}
    (out / "build.json").write_text(json.dumps(build, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(build, indent=2))
    print(f"static site built in {time.time() - t0:.1f}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
