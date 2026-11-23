"""Diagnosis on the pool (train rows steps 1-29 not in train_sub40k), scored by C0.
  python diagnose.py --pool_rows P.jsonl --pool_scores C0json_pool.parquet --val_scores C0_val.parquet --out DIR
Threshold = the F1-optimal threshold of C0 on the full val (same rule as eval_decisions.best_threshold).
Scores: parquet (id, y, p), or csv with the same columns when the file name ends with .csv.
Writes DIR/failures.jsonl (rows + "_diag": {p, kind}), DIR/ok_sample.jsonl (correctly classified reference rows),
DIR/diagnosis.json (counts, threshold, p-quantiles). Refuses to overwrite any of them.
kind: FN (y=1, p<thr), FP (y=0, p>=thr). Also flags high-confidence errors (FN p<0.1*thr, FP p>=max(0.9, thr)) and
boundary rows (|p - thr| < 0.05, correct or not) in the summary.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

ap = argparse.ArgumentParser()
ap.add_argument("--pool_rows", required=True)
ap.add_argument("--pool_scores", required=True)
ap.add_argument("--val_scores", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()


def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    return float(th[np.argmax(2 * pr[:-1] * rc[:-1] / (pr[:-1] + rc[:-1] + 1e-12))])


def load(path):
    """Scores (id, y, p): parquet, or csv when the file name ends with .csv (no parquet reader needed)."""
    return pd.read_csv(path) if str(path).endswith(".csv") else pd.read_parquet(path)


out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for f in ["failures.jsonl", "diagnosis.json", "ok_sample.jsonl"]:
    if (out / f).exists():
        raise SystemExit(f"{out / f} exists, not overwriting")
va = load(a.val_scores)
thr = best_threshold(va.y.values, va.p.values)
sc = load(a.pool_scores).set_index("id")
rows = [json.loads(l) for l in open(a.pool_rows)]
assert len(rows) == len(sc), (len(rows), len(sc))
p = sc.loc[[r["id"] for r in rows], "p"].values
y = np.array([r["meta"]["y"] for r in rows])
assert (y == sc.loc[[r["id"] for r in rows], "y"].values).all()
fn, fp = (y == 1) & (p < thr), (y == 0) & (p >= thr)
with open(out / "failures.jsonl", "w") as f:
    for i in np.where(fn | fp)[0]:
        r = dict(rows[i])
        r["_diag"] = {"p": float(p[i]), "kind": "FN" if fn[i] else "FP", "thr": thr}
        f.write(json.dumps(r) + "\n")
# Reference sample of CORRECTLY classified pool rows (2,000 per label) for M3's analysis prompts and the
# discriminability check.
rng = np.random.default_rng(0)
with open(out / "ok_sample.jsonl", "w") as f:
    for lab, okm in [(1, (y == 1) & ~fn), (0, (y == 0) & ~fp)]:
        ix = np.where(okm)[0]
        for i in rng.choice(ix, min(2000, len(ix)), replace=False):
            r = dict(rows[i])
            r["_diag"] = {"p": float(p[i]), "kind": "ok"}
            f.write(json.dumps(r) + "\n")
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
steps = np.array([r["meta"]["step"] for r in rows])
summ = {
    "threshold_from_val_F1": thr, "pool_rows": int(len(y)), "pool_illicit": int(y.sum()),
    "pool_AUPRC": float(average_precision_score(y, p)), "pool_AUROC": float(roc_auc_score(y, p)),
    "FN": int(fn.sum()), "FP": int(fp.sum()), "TP": int(((y == 1) & (p >= thr)).sum()),
    "FN_high_conf(p<0.1*thr)": int((fn & (p < 0.1 * thr)).sum()),
    "FP_high_conf(p>=max(0.9,thr))": int((fp & (p >= max(0.9, thr))).sum()),
    "boundary(|p-thr|<0.05)": int((np.abs(p - thr) < 0.05).sum()),
    "FN_by_step": {int(s): int(((steps == s) & fn).sum()) for s in sorted(set(steps.tolist()))},
    "FP_by_step": {int(s): int(((steps == s) & fp).sum()) for s in sorted(set(steps.tolist()))},
}
(out / "diagnosis.json").write_text(json.dumps(summ, indent=1))
print(json.dumps({k: v for k, v in summ.items() if not k.endswith("_by_step")}, indent=1))
