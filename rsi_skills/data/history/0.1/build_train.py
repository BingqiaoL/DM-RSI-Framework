"""Build a training file = base training rows + one set of added rows, shuffled with a fixed seed; run the shared QC.

  # every arm's raw output (Stage 1 usage, unchanged):
  python build_train.py --base D/train_sub40k.jsonl --data_dir D --arms_dir ARMS --pool_ok ok_sample.jsonl
         --failures failures.jsonl --out OUT --arms C1,M1,C2 [--arm_file synthetic.jsonl] [--n 2000]
  # a verified / topped-up / control file under its own name (e.g. the CLLM-filtered M2 rows):
  python build_train.py --base D/train_sub40k.jsonl --data_dir D --add VERIFIED/M2/verified.jsonl --name M2cllm
         --pool_ok ok_sample.jsonl --failures failures.jsonl --out OUT

Writes OUT/train_<name>/train.jsonl and OUT/train_<name>/qc_report.json; refuses to overwrite. Checks:
  * unique ids; added ids start with syn_ unless the row is a real diagnosis-pool row (id in --pool_ok / --failures);
    no id from val/test; row count = base + added (and = base + --n when --n is given);
  * every added row has the exact key structure / types of a real row and passes qc.check;
  * no added feature vector equals a val or test feature vector (counted, reported);
  * discriminability AUC: added rows vs real pool rows of the same label (ok_sample + same-label failures mix).
"""
import argparse
import json
import random
from pathlib import Path

import qc
from featurize import feature_names, to_matrix

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--data_dir", required=True)
ap.add_argument("--arms_dir", default="")
ap.add_argument("--arms", default="", help="comma list; reads <arms_dir>/<arm>/<arm_file>")
ap.add_argument("--arm_file", default="synthetic.jsonl", help="e.g. synthetic_full.jsonl after a top-up")
ap.add_argument("--add", default="", help="one jsonl of rows to add (e.g. verified.jsonl); needs --name")
ap.add_argument("--name", default="", help="output name (train_<name>); default = the arm")
ap.add_argument("--pool_ok", required=True)
ap.add_argument("--failures", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=None, help="expected number of added rows (checked only when given)")
ap.add_argument("--max_step", type=int, default=29, help="added rows must come from the training period")
a = ap.parse_args()

if a.add:
    if not a.name:
        raise SystemExit("--add needs --name")
    jobs = [(a.name, Path(a.add))]
else:
    arms = [x for x in a.arms.split(",") if x]
    if not arms or not a.arms_dir:
        raise SystemExit("give --arms with --arms_dir, or --add with --name")
    if a.name and len(arms) != 1:
        raise SystemExit("--name works with a single arm")
    jobs = [(a.name or arm, Path(a.arms_dir) / arm / a.arm_file) for arm in arms]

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
real_pool_ids = {r["id"] for r in ok} | {r["id"] for r in fails}

for name, src in jobs:
    d = Path(a.out) / f"train_{name}"
    if (d / "train.jsonl").exists():
        raise SystemExit(f"{d}/train.jsonl exists, not overwriting")
    add_lines = [l for l in open(src).read().splitlines() if l.strip()]
    add = [json.loads(l) for l in add_lines]
    rep = {"arm": name, "source": str(src), "n_added": len(add), "n_illicit_added": int(sum(r["meta"]["y"] for r in add)),
           "n_real_pool_rows_added": int(sum(r["id"] in real_pool_ids for r in add))}
    assert add, f"{name}: no rows in {src}"
    if a.n is not None:
        assert len(add) == a.n, f"{name}: {len(add)} rows, expected {a.n}"
    ids = [r["id"] for r in base + add]
    assert len(set(ids)) == len(ids), f"{name}: duplicate ids"
    assert not (set(r["id"] for r in add) & eval_ids), f"{name}: id overlaps val/test"
    odd = [r["id"] for r in add if not r["id"].startswith("syn_") and r["id"] not in real_pool_ids]
    assert not odd, f"{name}: {len(odd)} added ids are neither syn_* nor real diagnosis-pool rows, e.g. {odd[:3]}"
    bad_shape = sum(shape({k: v for k, v in r.items() if k != "state"}) != ref_shape or
                    set(r["state"]["features"]) != set(names) or r["state"]["entity"] != base[0]["state"]["entity"]
                    for r in add)
    rule_fail = sum(bool(qc.check(r["state"]["features"], names)) for r in add)
    eval_dup = sum(qc.feature_hash(r["state"]["features"]) in evalh for r in add)
    assert bad_shape == 0 and rule_fail == 0, f"{name}: shape {bad_shape}, rule failures {rule_fail}"
    rep.update(bad_shape=bad_shape, rule_fail=rule_fail, eval_feature_duplicates=eval_dup,
               steps_max=max(r["meta"]["step"] for r in add))
    assert rep["steps_max"] <= a.max_step, f"{name}: step {rep['steps_max']} > {a.max_step}"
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
    assert len(lines) == len(base) + len(add)
    (d / "qc_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
