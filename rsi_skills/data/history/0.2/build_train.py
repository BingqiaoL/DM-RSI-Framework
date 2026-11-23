"""Step 6 - training file = base training rows + verified generated rows (shuffled with a fixed seed), with checks.

  python build_train.py --config C.json --base train.jsonl --add VER/noise/verified.jsonl --eval val.jsonl,test.jsonl
         --out TRAIN/noise [--seed 0]

Checks (written to OUT/build_report.json; any failure stops before writing the training file):
  unique ids; no id of an eval row; every added row has the same nested key structure as a base row; every added
  row passes spec.check; no added feature vector equals an eval row (leak); row count = base + added.
Writes OUT/train.<jsonl|csv> in the config's format. The base rows are never changed or dropped.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from schema import DataSpec, read_rows, refuse_overwrite, write_rows


def _shape(x):
    if isinstance(x, dict):
        return {k: _shape(v) for k, v in x.items() if k != "_diag"}
    return "num" if isinstance(x, (int, float)) and not isinstance(x, bool) else type(x).__name__


def _h(v):
    return hashlib.md5(np.round(np.asarray(v, float), 8).tobytes()).hexdigest()


def build(spec, base, add, eval_rows=(), seed=0):
    rep = {"base": len(base), "added": len(add)}
    ids = [spec.id(r) for r in base + add]
    rep["duplicate_ids"] = len(ids) - len(set(ids))
    ev_ids = {spec.id(r) for r in eval_rows}
    rep["eval_ids_in_train"] = sum(i in ev_ids for i in ids)
    s0 = _shape(base[0]) if spec.fmt == "jsonl" else None
    rep["shape_mismatch"] = sum(_shape(r) != s0 for r in add) if s0 is not None else 0
    rep["rule_violations"] = sum(bool(spec.check(spec.feats(r))) for r in add)
    ev_h = {_h(x) for x in spec.matrix(list(eval_rows))} if eval_rows else set()
    rep["feature_leaks"] = sum(_h(x) in ev_h for x in spec.matrix(add)) if add else 0
    rep["ok"] = all(rep[k] == 0 for k in ["duplicate_ids", "eval_ids_in_train", "shape_mismatch", "rule_violations",
                                          "feature_leaks"])
    rows = [dict(r) for r in base + add]
    for r in rows:
        r.pop("_diag", None)
    random.Random(seed).shuffle(rows)
    rep["rows"] = len(rows)
    return rows, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--add", required=True)
    ap.add_argument("--eval", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = DataSpec(a.config)
    out = Path(a.out)
    dst = out / f"train.{spec.fmt}"
    refuse_overwrite(dst, out / "build_report.json")
    base = read_rows(a.base, spec.fmt)
    spec.fit(base)
    add = read_rows(a.add, "jsonl")
    ev = []
    for p in [x for x in a.eval.split(",") if x]:
        ev += read_rows(p, spec.fmt)
    rows, rep = build(spec, base, add, ev, a.seed)
    out.mkdir(parents=True, exist_ok=True)
    rep["inputs"] = vars(a)
    (out / "build_report.json").write_text(json.dumps(rep, indent=1))
    if not rep["ok"]:
        raise SystemExit(f"checks failed, training file not written: {json.dumps(rep)}")
    write_rows(dst, rows, spec.fmt)
    print(json.dumps({k: v for k, v in rep.items() if k != "inputs"}))


if __name__ == "__main__":
    main()
