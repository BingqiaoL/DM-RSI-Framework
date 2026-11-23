"""Comparison of retrained arms on test (CPU, login node, jev env).
  python report.py --res RES --runs C0=EL_full_lr5e6_sub40k_s0,C1=DG_json_C1_s0,... --test_rows T.jsonl
       --clusters clusters.json --per_sample per_sample.csv.gz --out OUT [--baseline C0] [--title "..."]
Per method: F1 threshold chosen on its own val (eval_decisions.best_threshold), test AUPRC / AUROC / F1 / P / R / ECE
(15 bins), pre/post step 43 AUPRC; paired bootstrap of the difference vs the baseline, resampling clusters of test rows
that share their newest listed transaction (500 draws), for AUPRC, AUROC, F1 (each method at its own val threshold) and
AUPRC before / after step 43; per failure-cluster metrics (M3 clusters applied to test rows: a test row is in a
cluster's region if its standardised log-feature distance to the centroid <= the cluster's p90 radius).
Missing methods (not finished yet) are skipped.
Outputs: comparison.csv (one row per method; dAUPRC_vs_<baseline>, dAUPRC_CI, AUPRC_CI), significance.csv (one row per
method x metric: value, difference, 95% CI, significant = CI excludes 0), per_cluster.csv, comparison.md.
Predictions: RES/<run>_val.parquet and RES/<run>_test.parquet (columns id, y, p, post43); a .csv with the same stem
is read when the .parquet is absent (no parquet reader needed, used by the tests).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True)
ap.add_argument("--runs", required=True)
ap.add_argument("--test_rows", required=True)
ap.add_argument("--clusters", default="")
ap.add_argument("--per_sample", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=500)
ap.add_argument("--baseline", default="C0", help="method key the differences are taken against")
ap.add_argument("--title", default="Stage 1 comparison (test, address features)")
a = ap.parse_args()
RES, OUT = Path(a.res), Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)


def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    return th[np.argmax(2 * pr[:-1] * rc[:-1] / (pr[:-1] + rc[:-1] + 1e-12))]


def to_md(df, index=True):
    """Markdown table without the optional `tabulate` dependency (not installed in the jev env)."""
    d = df.reset_index() if index else df
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)   # noqa: E731
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(lines)


def ece(y, p, bins=15):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())


def load_pred(stem):
    """DataFrame of RES/<stem>.parquet, else RES/<stem>.csv; None if neither exists."""
    if (RES / f"{stem}.parquet").exists():
        return pd.read_parquet(RES / f"{stem}.parquet")
    if (RES / f"{stem}.csv").exists():
        return pd.read_csv(RES / f"{stem}.csv")
    return None


def f1_at(y, p, t):
    yh = p >= t
    tp = (yh & (y == 1)).sum()
    pr, rc = tp / max(1, yh.sum()), tp / max(1, y.sum())
    return 2 * pr * rc / max(1e-12, pr + rc)


def metrics(y, p, post, t):
    return {"AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p),
            "AUPRC_pre43": average_precision_score(y[~post], p[~post]) if (~post).any() and y[~post].any() else np.nan,
            "AUPRC_post43": average_precision_score(y[post], p[post]) if post.any() and y[post].any() else np.nan,
            "F1": f1_at(y, p, t)}


METRICS = ["AUROC", "AUPRC", "AUPRC_pre43", "AUPRC_post43", "F1"]
runs = dict(kv.split("=") for kv in a.runs.split(","))
P, THR, rep = {}, {}, []
te_ids = None
for m, name in runs.items():
    va, te = load_pred(f"{name}_val"), load_pred(f"{name}_test")
    if va is None or te is None:
        rep.append(f"- {m} ({name}): not finished, skipped")
        continue
    if te_ids is None:
        te_ids = te.id.values
        Y = te.y.values.astype(int)
        POST = te.post43.values.astype(bool)
    te = te.set_index("id").loc[te_ids]
    assert (te.y.values == Y).all()
    THR[m] = best_threshold(va.y.values, va.p.values)
    P[m] = te.p.values
sel = {}
for m, name in runs.items():
    f = RES / "ckpt_select" / f"{name}_selection.json"
    if f.exists():
        sel[m] = json.loads(f.read_text())["selected"]

rows = []
for m in P:
    p, yhat = P[m], P[m] >= THR[m]
    tp = int((yhat & (Y == 1)).sum())
    prec, rec = tp / max(1, yhat.sum()), tp / Y.sum()
    rows.append({"method": m, "run": runs[m], "ckpt": sel.get(m, "?"), "AUPRC": average_precision_score(Y, p),
                 "AUPRC_pre43": average_precision_score(Y[~POST], p[~POST]),
                 "AUPRC_post43": average_precision_score(Y[POST], p[POST]), "AUROC": roc_auc_score(Y, p),
                 "F1": 2 * prec * rec / max(1e-12, prec + rec), "P": prec, "R": rec, "ECE": ece(Y, p), "thr": THR[m]})
tab = pd.DataFrame(rows).set_index("method")

# paired cluster bootstrap vs the baseline (same resampled rows for every method and metric)
BASE = a.baseline
ps = pd.read_csv(a.per_sample, usecols=["id", "newest_tx"]).set_index("id")
cl = ps.loc[te_ids, "newest_tx"].values
uc, inv = np.unique(cl, return_inverse=True)
members = pd.Series(np.arange(len(te_ids))).groupby(inv).apply(np.array).values
rng = np.random.default_rng(0)
B = {m: {k: [] for k in METRICS} for m in P}
for _ in range(a.boot):
    idx = np.concatenate(members[rng.integers(0, len(members), len(members))])
    for m in P:
        r = metrics(Y[idx], P[m][idx], POST[idx], THR[m])
        for k in METRICS:
            B[m][k].append(r[k])
B = {m: {k: np.array(v) for k, v in d.items()} for m, d in B.items()}
slines = []
if BASE in P:
    for m in P:
        d = B[m]["AUPRC"] - B[BASE]["AUPRC"]
        tab.loc[m, f"dAUPRC_vs_{BASE}"] = tab.loc[m, "AUPRC"] - tab.loc[BASE, "AUPRC"]
        tab.loc[m, "dAUPRC_CI"] = f"[{np.quantile(d, .025):+.3f}, {np.quantile(d, .975):+.3f}]"
        tab.loc[m, "AUPRC_CI"] = f"[{np.quantile(B[m]['AUPRC'], .025):.3f}, {np.quantile(B[m]['AUPRC'], .975):.3f}]"
    full = {m: metrics(Y, P[m], POST, THR[m]) for m in P}
    srow, wide = [], []
    for m in P:
        if m == BASE:
            continue
        w = {"method": m}
        for k in METRICS:
            d = B[m][k] - B[BASE][k]
            d = d[~np.isnan(d)]
            lo, hi = (np.quantile(d, .025), np.quantile(d, .975)) if len(d) else (np.nan, np.nan)
            sig = bool(lo > 0 or hi < 0)
            srow.append({"method": m, "baseline": BASE, "metric": k, "value": full[m][k], "baseline_value": full[BASE][k],
                         "diff": full[m][k] - full[BASE][k], "ci_lo": lo, "ci_hi": hi, "significant": sig})
            w[k] = f"{full[m][k]:.3f} ({full[m][k] - full[BASE][k]:+.3f} [{lo:+.3f}, {hi:+.3f}]){'*' if sig else ''}"
        wide.append(w)
    pd.DataFrame(srow).to_csv(OUT / "significance.csv", index=False)
    wide.append({"method": f"{BASE} (baseline)", **{k: f"{full[BASE][k]:.3f}" for k in METRICS}})
    slines = ["", f"## Differences vs {BASE} (value, difference, 95% CI from {a.boot} paired cluster-bootstrap draws; "
              "* = the interval excludes 0; F1 at each method's own val threshold)", "", to_md(pd.DataFrame(wide), index=False)]
else:
    rep.append(f"- baseline {BASE} has no predictions: no differences computed")
tab.to_csv(OUT / "comparison.csv")

# per failure-cluster regions
clines = []
if a.clusters and Path(a.clusters).exists():
    C = json.loads(Path(a.clusters).read_text())
    names, mu, sd = C["names"], np.array(C["scaler"]["mu"]), np.array(C["scaler"]["sd"])
    feats = {}
    for l in open(a.test_rows):
        r = json.loads(l)
        feats[r["id"]] = [float(r["state"]["features"][k]) for k in names]
    Z = (np.log1p(np.array([feats[i] for i in te_ids])) - mu) / sd
    crow = []
    for kind in ["FN", "FP"]:
        for g, grp in enumerate(C[kind]["groups"]):
            inr = np.linalg.norm(Z - np.array(grp["centroid"]), axis=1) <= grp["radius_p90"]
            rec = {"cluster": f"{kind}{g}", "pattern": grp.get("pattern", "")[:120], "test_rows": int(inr.sum()),
                   "test_illicit": int(Y[inr].sum())}
            for m in P:
                yh = P[m] >= THR[m]
                if kind == "FN":   # illicit rows the cluster is about: recall
                    k = inr & (Y == 1)
                    rec[m] = float(yh[k].mean()) if k.sum() else np.nan
                else:              # licit rows: false-positive rate (lower is better)
                    k = inr & (Y == 0)
                    rec[m] = float(yh[k].mean()) if k.sum() else np.nan
            crow.append(rec)
    ct = pd.DataFrame(crow)
    ct.to_csv(OUT / "per_cluster.csv", index=False)
    clines = ["", "## Failure-cluster regions on test (FN*: recall of illicit rows, higher is better; "
              "FP*: false-positive rate of licit rows, lower is better)", "", to_md(ct, index=False)]

md = [f"# {a.title}", "", *rep, "",
      to_md(tab), *slines, *clines]
(OUT / "comparison.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
