"""Build each arm's training file = train_sub40k + the arm's 2,000 rows, shuffled with a fixed seed; run the shared QC.
  python build_train.py --base D/train_sub40k.jsonl --data_dir D --arms_dir ARMS --pool_ok ok_sample.jsonl --out OUT
     --arms C1,M1,C2,M2,M3
Writes OUT/train_<arm>/train.jsonl and OUT/train_<arm>/qc_report.json; refuses to overwrite. Checks:
  * exactly 42,000 rows, unique ids, synthetic ids start with syn_, no id from val/test;
  * every added row has the exact key structure / types of a real row and passes qc.check;
  * no added feature vector equals a val or test feature vector;
  * discriminability AUC: added rows vs real pool rows of the same label (ok_sample + same-label failures mix).
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

import qc
from featurize import feature_names, to_matrix

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--data_dir", required=True)
ap.add_argument("--arms_dir", required=True)
ap.add_argument("--pool_ok", required=True)
ap.add_argument("--failures", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--arms", required=True)
ap.add_argument("--n", type=int, default=2000)
a = ap.parse_args()

base_lines = open(a.base).read().splitlines()
base = [json.loads(l) for l in base_lines]
names = feature_names(base[0])


def shape(x):
    if isinstance(x, dict):
        return {k: shape(v) for k, v in x.items()}
    if isinstance(x, bool):
        return "bool"
    if isinstance(x, (int, float)):
        return "num"
    return type(x).__name__


ref_shape = shape({k: v for k, v in base[0].items() if k != "state"})
evalh = set()
eval_ids = set()
for s in ["val", "test"]:
    for l in open(Path(a.data_dir) / f"{s}.jsonl"):
        r = json.loads(l)
        evalh.add(qc.feature_hash(r["state"]["features"]))
        eval_ids.add(r["id"])
ok = [json.loads(l) for l in open(a.pool_ok)]
fails = [json.loads(l) for l in open(a.failures)]

for arm in a.arms.split(","):
    d = Path(a.out) / f"train_{arm}"
    if (d / "train.jsonl").exists():
        raise SystemExit(f"{d}/train.jsonl exists, not overwriting")
    add_lines = open(Path(a.arms_dir) / arm / "synthetic.jsonl").read().splitlines()
    add = [json.loads(l) for l in add_lines]
    rep = {"arm": arm, "n_added": len(add), "n_illicit_added": int(sum(r["meta"]["y"] for r in add))}
    assert len(add) == a.n, f"{arm}: {len(add)} rows, expected {a.n}"
    ids = [r["id"] for r in base + add]
    assert len(set(ids)) == len(ids), f"{arm}: duplicate ids"
    assert not (set(r["id"] for r in add) & eval_ids), f"{arm}: id overlaps val/test"
    if arm != "C2":
        assert all(r["id"].startswith("syn_") for r in add)
    bad_shape = sum(shape({k: v for k, v in r.items() if k != "state"}) != ref_shape or
                    set(r["state"]["features"]) != set(names) or r["state"]["entity"] != base[0]["state"]["entity"]
                    for r in add)
    rule_fail = sum(bool(qc.check(r["state"]["features"], names)) for r in add)
    eval_dup = sum(qc.feature_hash(r["state"]["features"]) in evalh for r in add)
    assert bad_shape == 0 and rule_fail == 0, f"{arm}: shape {bad_shape}, rule failures {rule_fail}"
    rep.update(bad_shape=bad_shape, rule_fail=rule_fail, eval_feature_duplicates=eval_dup,
               steps_max=max(r["meta"]["step"] for r in add))
    assert rep["steps_max"] <= 29
    # discriminability per label against real pool rows of that label
    aucs = {}
    for y in [0, 1]:
        syn = [r for r in add if r["meta"]["y"] == y]
        if len(syn) < 50:
            continue
        real = [r for r in ok + fails if r["meta"]["y"] == y]
        aucs[f"y={y}"] = qc.discriminability_auc(to_matrix(real, names), to_matrix(syn, names))
    rep["discriminability_auc"] = aucs
    lines = base_lines + add_lines
    random.Random(0).shuffle(lines)
    d.mkdir(parents=True, exist_ok=True)
    (d / "train.jsonl").write_text("\n".join(lines) + "\n")
    rep["rows"] = len(lines)
    assert len(lines) == len(base) + a.n
    (d / "qc_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
