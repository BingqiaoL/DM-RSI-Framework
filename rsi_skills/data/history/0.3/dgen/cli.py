"""dgen command line. Every command takes the run config (configs/*.yaml)."""
from __future__ import annotations

import argparse
import json
import sys

from dgen import __version__
from dgen.recipe import normalize, spec_hash
from dgen.run import Run
from dgen.schema import load_mapping


def _pairs(s: str) -> dict:
    out = {}
    for kv in [x for x in s.split(",") if x]:
        k, _, v = kv.partition("=")
        if not v:
            raise SystemExit(f"--runs expects key=score_name pairs, got {kv!r}")
        out[k] = v
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dgen", description=f"Data Generation RSI ({__version__})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("check", help="load the inputs, check schema rules on real rows and score files (writes nothing)")
    a.add_argument("config")
    a = sub.add_parser("diagnose", help="failures on the pool, weakness types, learnability, findings -> diagnosis.md")
    a.add_argument("config")
    a = sub.add_parser("generate", help="generate + check + filter every new recipe in <out>/recipes (or --recipe)")
    a.add_argument("config")
    a.add_argument("--recipe", action="append", default=[], help="recipe file(s) instead of <out>/recipes/")
    a = sub.add_parser("hash", help="print the hash of a recipe file (no output written)")
    a.add_argument("recipe")
    a = sub.add_parser("build", help="training file = training rows + verified rows of one recipe")
    a.add_argument("config")
    a.add_argument("hash")
    a.add_argument("--name")
    a = sub.add_parser("compare", help="A/B on VAL score files of retrained models (paired bootstrap by step)")
    a.add_argument("config")
    a.add_argument("--runs", required=True, help="key=score_name,...  key = a recipe hash (or map with --recipes)")
    a.add_argument("--baseline", required=True, help="key of the baseline model in --runs")
    a.add_argument("--tag", required=True)
    a.add_argument("--recipes", default="", help="key=recipe_hash,... when the keys are not recipe hashes")
    a = sub.add_parser("final-test", help="the same comparison on TEST, once per run (ask the user first)")
    a.add_argument("config")
    a.add_argument("--allow-test", action="store_true", required=True)
    a.add_argument("--runs", required=True)
    a.add_argument("--baseline", required=True)
    a.add_argument("--tag", required=True)
    a.add_argument("--recipes", default="")
    a.add_argument("--again", action="store_true", help="re-run although final_test.json exists (ask the user first)")
    a = sub.add_parser("record", help="RSI Learning Record for one recipe (never overwritten)")
    a.add_argument("config")
    a.add_argument("hash")
    a.add_argument("--title")
    a = sub.add_parser("report", help="rewrite report.md and the quality reports (e.g. after the spot-check is filled in)")
    a.add_argument("config")
    args = ap.parse_args(argv)

    if args.cmd == "hash":
        s = normalize(load_mapping(args.recipe))
        print(spec_hash(s))
        return 0
    run = Run(args.config)
    if args.cmd == "check":
        out = run.check()
        print(json.dumps(out, indent=1, default=str))
        return 1 if out["errors"] else 0
    if args.cmd == "diagnose":
        rec = run.diagnose()
        print(json.dumps(rec, indent=1, default=str))
        print(f"diagnosis: {run.D / 'diagnosis.md'}\nnext: write 1-4 recipes (with note:) into {run.out / 'recipes'}/")
    elif args.cmd == "generate":
        if args.recipe:
            for p in args.recipe:
                raw = load_mapping(p)
                raw.setdefault("name", p.rsplit("/", 1)[-1].rsplit(".", 1)[0])
                run.generate(raw, path=p)
        else:
            run.generate_proposals()
        print(f"report: {run.out / 'report.md'}")
    elif args.cmd == "build":
        rep = run.build(args.hash, args.name)
        print(json.dumps({k: v for k, v in rep.items() if k != "inputs"}, indent=1, default=str))
        if not rep["ok"]:
            return 1
    elif args.cmd in ("compare", "final-test"):
        runs, rec = _pairs(args.runs), _pairs(args.recipes)
        if args.baseline not in runs:
            raise SystemExit(f"--baseline {args.baseline} is not a key of --runs")
        if args.cmd == "compare":
            r = run.compare(runs, args.baseline, args.tag, rec)
            print(f"written: {run.out / 'compare' / args.tag / 'compare.md'}")
        else:
            r = run.final_test(runs, args.baseline, args.tag, rec, again=args.again)
            print(f"written: {run.out / 'final_test' / args.tag / 'final_test.md'}")
        for x in r["result"]["diffs"]:
            if x["metric"] == r["primary"]:
                ci = f"[{x['lo']:+.4f}, {x['hi']:+.4f}]" if x["lo"] is not None else ""
                print(f"  {x['run']}: {x['metric']} {x['value']:.4f} ({x['diff']:+.4f} {ci}){'  PASS' if x.get('passes_accept') else ''}")
    elif args.cmd == "record":
        print(run.record(args.hash, args.title))
    elif args.cmd == "report":
        for h in run.generated():
            run.write_quality_report(h)
        print(run.write_report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
