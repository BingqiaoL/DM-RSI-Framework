"""Verify several arms with one shared CLLM reference, then write spot-check sheets and quality reports.

  python run_verify.py --train_rows train_sub40k.jsonl --pool_rows pool.jsonl --arms_dir ARMS
         --arms C1:synthetic,M1:synthetic,C2:synthetic,M2:synthetic_full,M3:synthetic_full
         --methods cllm,cleanlab,aum,dataiq --filter cllm --qc_dir QC --comparison report/comparison.csv --out OUT
         [--failures failures.jsonl --clusters ARMS/M3/clusters.json]
Per arm OUT/<arm>/: flags.jsonl, verified.jsonl, removed_ids.txt, verify_summary.json, spotcheck_50.jsonl + .csv,
quality_report.md.  QC: <qc_dir>/qc_<arm>.json (build_train.py output).
With --failures: also OUT/learnability.json (real failures per kind / cluster, and the seeds each arm used), computed
with the same reference model and shown in the quality reports.

Safety: refuses to run if OUT/<arm>/ already holds verification outputs (use a new --out, or --overwrite).
Spot-check sheets are NEVER overwritten, with or without --overwrite: an existing sheet is kept as it is.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import featurize
import quality_report
import spotcheck
from verify import (CLLMReference, check_filter, label, learnability_report, load_provenance, read, refuse_overwrite,
                    summarize, verify_arm)

ap = argparse.ArgumentParser()
ap.add_argument("--train_rows", required=True)
ap.add_argument("--pool_rows", required=True)
ap.add_argument("--arms_dir", required=True)
ap.add_argument("--arms", required=True)
ap.add_argument("--methods", default="cllm")
ap.add_argument("--filter", default="cllm")
ap.add_argument("--qc_dir", default="")
ap.add_argument("--comparison", default="")
ap.add_argument("--failures", default="", help="failures.jsonl -> also write OUT/learnability.json (needs cllm)")
ap.add_argument("--clusters", default="", help="clusters.json for the per-cluster learnability")
ap.add_argument("--n_spot", type=int, default=50)
ap.add_argument("--out", required=True)
ap.add_argument("--overwrite", action="store_true", help="recompute verification outputs (spot-check sheets are kept)")
a = ap.parse_args()
specs = [x.split(":") for x in a.arms.split(",")]
methods = a.methods.split(",")
check_filter(a.filter or None, methods)
for arm, _ in specs:
    refuse_overwrite(Path(a.out) / arm, a.overwrite)
train, pool = read(a.train_rows), read(a.pool_rows)
names = featurize.feature_names(train[0])
real = train + pool
real_feats = {r["id"]: r["state"]["features"] for r in real}
ref = CLLMReference(featurize.to_matrix(real, names), np.array([label(r) for r in real]), [r["id"] for r in real]) \
    if "cllm" in methods else None
jt = Path(a.arms_dir) / "judge_threshold.json"
lpath = Path(a.out) / "learnability.json"
if a.failures and ref is not None:
    if lpath.exists():
        print(f"{lpath} exists: kept as is", flush=True)
    else:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        lpath.write_text(json.dumps(learnability_report(ref, [r["id"] for r in real], read(a.failures), a.clusters,
                                                        a.arms_dir, a.arms), indent=1, ensure_ascii=False))
# Pass 1: everything that uses XGBoost only (CLLM, cleanlab) for all arms; pass 2: torch methods (AUM, Data-IQ).
# Calling XGBoost after torch in the same process can deadlock on macOS (two OpenMP runtimes).
xgb_m = [m for m in methods if m in ("cllm", "cleanlab")]
torch_m = [m for m in methods if m in ("aum", "dataiq")]
res = {}
for arm, fn in specs:
    adir = Path(a.arms_dir) / arm
    rows, prov = read(adir / f"{fn}.jsonl"), load_provenance(adir)
    res[arm] = [rows, prov, verify_arm(train, pool, rows, prov, xgb_m, None, ref=ref, names=names)]
    print(arm, "xgb methods done", flush=True)
for arm, fn in specs:
    rows, prov, (_, s1, pr1, _) = res[arm]
    if torch_m:
        _, s2, pr2, _ = verify_arm(train, pool, rows, prov, torch_m, None, names=names)
        for d1, d2 in zip(pr1, pr2):
            d1.update({k: v for k, v in d2.items() if k not in d1})
    assert all(isinstance(d[m], bool) for d in pr1 for m in methods), "flag fields must be booleans"
    flags = {m: np.array([d[m] for d in pr1], dtype=bool) for m in methods}
    keep = ~flags[a.filter] if a.filter else np.ones(len(rows), bool)
    for d, k in zip(pr1, keep):
        d["kept"] = bool(k)
    summ = summarize(np.array([label(r) for r in rows]), flags, keep, a.filter,
                     np.array([d.get("cllm_group", "") for d in pr1], dtype=object) if "cllm" in methods else None)
    summ.update(arm=arm, arm_file=f"{fn}.jsonl", methods=methods)
    per_row = pr1
    adir = Path(a.arms_dir) / arm
    o = Path(a.out) / arm
    o.mkdir(parents=True, exist_ok=True)
    with open(o / "flags.jsonl", "w") as f:
        f.writelines(json.dumps(d) + "\n" for d in per_row)
    kept = [r for r, k in zip(rows, keep) if k]
    with open(o / "verified.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in kept)
    (o / "removed_ids.txt").write_text("".join(r["id"] + "\n" for r, k in zip(rows, keep) if not k))
    (o / "verify_summary.json").write_text(json.dumps(summ, indent=1))
    spath = o / f"spotcheck_{a.n_spot}.jsonl"
    sheet = spotcheck.ensure_sheets(spath, lambda: spotcheck.make_sheet(kept, {d["id"]: d for d in per_row}, prov, a.n_spot),
                                    real_feats, prov)
    stale = {d["id"] for d in sheet} - {r["id"] for r in kept}
    if stale:
        print(f"WARNING {arm}: {len(stale)} rows of the existing spot-check sheet are not in the new verified.jsonl "
              f"(the sheet was drawn from an earlier run); move the old sheet away to draw a new one", flush=True)
    qcp = Path(a.qc_dir) / f"qc_{arm}.json" if a.qc_dir else None
    qc = json.loads(qcp.read_text()) if qcp and qcp.exists() else None
    md = quality_report.build(arm, adir, qc, o, json.loads(jt.read_text()) if jt.exists() else None,
                              spath, a.comparison or None, arm, learnability=lpath if lpath.exists() else None)
    (o / "quality_report.md").write_text(md)
    print(arm, json.dumps(summ["flag_rate"]), "kept", summ["kept"], flush=True)
