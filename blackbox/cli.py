"""``blackbox`` command line: eval, gate, baseline, seed, show."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import evals

DEFAULT_GOLDEN = "evals/golden.jsonl"
DEFAULT_BASELINE = "evals/baseline.json"
DEFAULT_TARGET = "demo.rag:make_target"


def _parse_sets(pairs: list[str]) -> dict[str, str]:
    out = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        out[key.strip()] = value.strip()
    return out


def _run(args: argparse.Namespace) -> evals.Scorecard:
    options = _parse_sets(args.set)
    target = evals.load_target(args.target, options)
    cases = evals.load_golden(args.golden)
    config = getattr(target, "config", options)
    return evals.run_eval(cases, target, config=config, golden_path=args.golden)


def _add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--golden", default=DEFAULT_GOLDEN, help="golden dataset (JSONL)")
    p.add_argument("--target", default=DEFAULT_TARGET, help="system under test, 'module:factory'")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="option passed to the target factory (repeatable), e.g. --set prompt=v1")
    p.add_argument("--json", metavar="PATH", help="also write the full scorecard as JSON")


def cmd_eval(args: argparse.Namespace) -> int:
    card = _run(args)
    print(evals.format_scorecard(card))
    if args.json:
        Path(args.json).write_text(json.dumps(card.to_dict(), indent=2) + "\n", encoding="utf-8")
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    card = _run(args)
    print(evals.format_scorecard(card))
    evals.save_baseline(card, args.baseline)
    print(f"\nbaseline written to {args.baseline}")
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    path = Path(args.baseline)
    if not path.exists():
        print(f"no baseline at {path}; create one with `blackbox baseline`", file=sys.stderr)
        return 2
    baseline = json.loads(path.read_text(encoding="utf-8"))
    card = _run(args)
    print(evals.format_scorecard(card))
    print()
    result = evals.gate(card, baseline, tolerance=args.tolerance)
    print(evals.format_gate(result))
    if args.json:
        Path(args.json).write_text(json.dumps({"gate": result.to_dict(), "scorecard": card.to_dict()}, indent=2) + "\n",
                                   encoding="utf-8")
    return 0 if result.passed else 1


def cmd_seed(args: argparse.Namespace) -> int:
    from demo.seed import seed

    summary = seed(args.db, simulate_latency=not args.fast, reset=True)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    from .replay import explain, timeline
    from .store import Store

    store = Store(args.db)
    t = store.get_trace(args.trace_id)
    if t is None:
        print(f"trace {args.trace_id} not found in {args.db}", file=sys.stderr)
        return 1
    print(f"trace {t['id']}  [{t['status']}]  app {t['app_version']}  {t['latency_ms']:.1f} ms  model {t['model']}")
    for ev in timeline(t):
        if ev["kind"] == "span":
            print(f"  +{ev['offset_ms']:8.2f} ms  {ev['title']:<18} {ev['latency_ms']:8.2f} ms")
            for ch in ev.get("chunks") or []:
                print(f"        #{ch['rank']} {ch['chunk_id']:<26} score {ch['score']:.3f}")
        elif ev["kind"] in ("request", "answer", "error"):
            body = ev.get("question") or ev.get("answer") or ev.get("error")
            print(f"  {ev['title']}: {body}")
    for claim in explain(t):
        mark = "OK " if claim["supported"] else "!! "
        print(f"  {mark}{claim['text']}\n       -> {claim['reason']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="blackbox", description="BLACK BOX - the flight recorder for AI apps")
    sub = p.add_subparsers(dest="command", required=True)

    e = sub.add_parser("eval", help="run the golden set and print a scorecard")
    _add_run_args(e)
    e.set_defaults(func=cmd_eval)

    b = sub.add_parser("baseline", help="run the golden set and store the result as the gate baseline")
    _add_run_args(b)
    b.add_argument("--baseline", default=DEFAULT_BASELINE)
    b.set_defaults(func=cmd_baseline)

    g = sub.add_parser("gate", help="exit 1 if any metric drops below the stored baseline")
    _add_run_args(g)
    g.add_argument("--baseline", default=DEFAULT_BASELINE)
    g.add_argument("--tolerance", type=float, default=0.0, help="allowed drop per metric (default 0)")
    g.set_defaults(func=cmd_gate)

    s = sub.add_parser("seed", help="(re)create the demo trace database with a simulated week of traffic")
    s.add_argument("--db", default="blackbox.db")
    s.add_argument("--fast", action="store_true", help="skip the FakeLLM's simulated network latency")
    s.set_defaults(func=cmd_seed)

    sh = sub.add_parser("show", help="print a recorded trace as a timeline")
    sh.add_argument("trace_id")
    sh.add_argument("--db", default="blackbox.db")
    sh.set_defaults(func=cmd_show)
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "" not in sys.path and str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))  # let --target import modules from the working directory
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
