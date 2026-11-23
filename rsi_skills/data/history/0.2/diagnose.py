"""Step 1 - find the model's failures on labelled rows it was not trained on (the "diagnosis set").

  python diagnose.py --config C.json --rows pool.jsonl --pred model_pool.csv (--thr_pred model_val.csv | --thr 0.5) --out DIAG

--rows   labelled rows the model did NOT train on (held-out part of the training period; val works if nothing else
         exists, but then val can no longer be used to choose between data sets)
--pred   the model's predictions on those rows: csv or parquet with columns id, p (p = probability of label 1)
Threshold: --thr, or the F1-optimal threshold on --thr_pred (predictions on val).
Writes DIAG/failures.jsonl (rows + "_diag": {p, kind, thr}; kind FN = label 1 predicted 0, FP = label 0 predicted 1),
DIAG/ok_sample.jsonl (up to --n_ok correctly predicted rows per label: the reference for weakness descriptions and
quality checks), DIAG/diagnosis.json (counts, high-confidence errors, boundary rows, per-group counts).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from schema import DataSpec, read_rows, refuse_overwrite


def load_pred(path):
    import pandas as pd
    return pd.read_csv(path) if str(path).endswith(".csv") else pd.read_parquet(path)


def best_threshold(y, p):
    from sklearn.metrics import precision_recall_curve
    pr, rc, th = precision_recall_curve(y, p)
    return float(th[np.argmax(2 * pr[:-1] * rc[:-1] / (pr[:-1] + rc[:-1] + 1e-12))])


def diagnose(spec, rows, p, thr, n_ok=2000, seed=0):
    y = np.array([spec.y(r) for r in rows])
    fn, fp = (y == 1) & (p < thr), (y == 0) & (p >= thr)
    fails = []
    for i in np.where(fn | fp)[0]:
        r = dict(rows[i])
        r["_diag"] = {"p": float(p[i]), "kind": "FN" if fn[i] else "FP", "thr": thr}
        fails.append(r)
    rng = np.random.default_rng(seed)
    ok = []
    for lab, m in [(1, (y == 1) & ~fn), (0, (y == 0) & ~fp)]:
        ix = np.where(m)[0]
        for i in rng.choice(ix, min(n_ok, len(ix)), replace=False):
            r = dict(rows[i])
            r["_diag"] = {"p": float(p[i]), "kind": "ok"}
            ok.append(r)
    from sklearn.metrics import average_precision_score, roc_auc_score
    summ = {"threshold": thr, "rows": int(len(y)), "positives": int(y.sum()),
            "AUPRC": float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else None,
            "AUROC": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
            "TP": int(((y == 1) & (p >= thr)).sum()), "FN": int(fn.sum()), "FP": int(fp.sum()),
            "TN": int(((y == 0) & (p < thr)).sum()),
            "FN_high_conf(p<0.1*thr)": int((fn & (p < 0.1 * thr)).sum()),
            "FP_high_conf(p>=max(0.9,thr))": int((fp & (p >= max(0.9, thr))).sum()),
            "boundary(|p-thr|<0.05)": int((np.abs(p - thr) < 0.05).sum())}
    if spec.group_path:
        g = np.array([str(spec.group(r)) for r in rows])
        summ["by_group"] = {k: {"rows": int((g == k).sum()), "FN": int(((g == k) & fn).sum()),
                                "FP": int(((g == k) & fp).sum())} for k in sorted(set(g), key=_natural)}
    return fails, ok, summ


def _natural(s):
    try:
        return (0, float(s))
    except ValueError:
        return (1, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--thr_pred", default="")
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--n_ok", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    refuse_overwrite(out / "failures.jsonl", out / "ok_sample.jsonl", out / "diagnosis.json")
    spec = DataSpec(a.config)
    rows = read_rows(a.rows, spec.fmt)
    pr = load_pred(a.pred)
    pr["id"] = pr["id"].astype(str)
    pr = pr.set_index("id")
    ids = [spec.id(r) for r in rows]
    missing = [i for i in ids if i not in pr.index]
    if missing:
        raise SystemExit(f"{len(missing)} rows have no prediction (e.g. {missing[:3]})")
    p = pr.loc[ids, "p"].values.astype(float)
    if "y" in pr.columns:
        y_pred_file = pr.loc[ids, "y"].values.astype(int)
        y_rows = np.array([spec.y(r) for r in rows])
        if not (y_pred_file == y_rows).all():
            raise SystemExit("labels in --pred differ from labels in --rows")
    if a.thr is not None:
        thr = a.thr
    elif a.thr_pred:
        tv = load_pred(a.thr_pred)
        thr = best_threshold(tv["y"].values.astype(int), tv["p"].values.astype(float))
    else:
        raise SystemExit("give --thr or --thr_pred")
    fails, ok, summ = diagnose(spec, rows, p, thr, a.n_ok)
    out.mkdir(parents=True, exist_ok=True)
    for name, rs in [("failures.jsonl", fails), ("ok_sample.jsonl", ok)]:
        with open(out / name, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rs)
    summ["inputs"] = {"rows": a.rows, "pred": a.pred, "thr_from": a.thr_pred or "given"}
    (out / "diagnosis.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k not in ("by_group", "inputs")}, indent=1))


if __name__ == "__main__":
    main()
