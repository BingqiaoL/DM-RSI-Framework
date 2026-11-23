"""Step 6 - training file = base training rows + verified generated rows (shuffled with a fixed seed), with checks.

Checks (written to build_report.json; any failure stops before the training file is written):
  unique ids; no id of an eval row; every added row has the same nested key structure as a base row; every added
  row passes spec.check; no added feature vector equals an eval row (leak); row count = base + added.
Output: train.<jsonl|csv> in the schema's format. The base rows are never changed or dropped.
"""
import hashlib
import random

import numpy as np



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
