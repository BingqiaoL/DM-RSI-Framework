"""Step 7 - A/B comparison of models retrained with and without the generated data (works on prediction files only).

  python ab_compare.py --runs A=base_test.csv:base_val.csv,B=noise_test.csv:noise_val.csv --baseline A
         [--config C.json --rows test.jsonl [--weakness DIAG/weakness.json]] [--boot 1000] --out AB

Each run: predictions on test (csv/parquet: id, y, p) and, after ":", on val (F1 threshold is chosen on each run's
own val; without val the threshold is 0.5). All runs must cover the same test ids with the same labels.
Metrics: AUPRC, AUROC, F1, precision, recall, Brier, ECE (15 bins); per group (config "group", e.g. time step) AUPRC;
per weakness region (weakness.py types applied to test rows): recall for FN* regions, false-positive rate for FP*.
Paired bootstrap of (run - baseline): the same resampled rows for every run; with --cluster_col (a column of the
prediction file of the baseline) whole clusters are resampled (use it when test rows are not independent).
"significant" = the 95% interval excludes 0. Writes AB/comparison.md, AB/comparison.csv, AB/significance.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from diagnose import best_threshold, load_pred


def ece(y, p, bins=15):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def metrics(y, p, t):
    yh = p >= t
    tp = int((yh & (y == 1)).sum())
    pr, rc = tp / max(1, yh.sum()), tp / max(1, y.sum())
    two = 0 < y.sum() < len(y)
    return {"AUPRC": average_precision_score(y, p) if two else np.nan, "AUROC": roc_auc_score(y, p) if two else np.nan,
            "F1": 2 * pr * rc / max(1e-12, pr + rc), "precision": pr, "recall": rc,
            "Brier": float(np.mean((p - y) ** 2)), "ECE": ece(y, p)}


BOOT = ["AUPRC", "AUROC", "F1", "Brier"]


def to_md(df):
    f = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)  # noqa: E731
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


def compare(runs, baseline, boot=1000, cluster=None, groups=None, regions=None, seed=0):
    """runs: {name: (test_df, val_df or None)} -> (table, significance rows, group table, region table)."""
    names = list(runs)
    ids = runs[baseline][0]["id"].astype(str).values
    Y = runs[baseline][0]["y"].values.astype(int)
    P, T = {}, {}
    for m in names:
        te, va = runs[m]
        te = te.assign(id=te["id"].astype(str)).set_index("id")
        if set(te.index) != set(ids):
            raise SystemExit(f"{m}: test ids differ from {baseline}")
        te = te.loc[ids]
        if not (te["y"].values.astype(int) == Y).all():
            raise SystemExit(f"{m}: test labels differ")
        P[m] = te["p"].values.astype(float)
        T[m] = best_threshold(va["y"].values.astype(int), va["p"].values.astype(float)) if va is not None else 0.5
    tab = pd.DataFrame([{"run": m, "thr": T[m], **metrics(Y, P[m], T[m])} for m in names])
    if cluster is not None:
        _, inv = np.unique(cluster, return_inverse=True)
        members = [np.where(inv == c)[0] for c in range(inv.max() + 1)]
    else:
        members = None
    rng = np.random.default_rng(seed)
    B = {m: {k: [] for k in BOOT} for m in names}
    for _ in range(boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))]) if members \
            else rng.integers(0, len(Y), len(Y))
        for m in names:
            r = metrics(Y[idx], P[m][idx], T[m])
            for k in BOOT:
                B[m][k].append(r[k])
    full = {m: metrics(Y, P[m], T[m]) for m in names}
    sig = []
    for m in names:
        if m == baseline:
            continue
        for k in BOOT:
            d = np.array(B[m][k]) - np.array(B[baseline][k])
            d = d[~np.isnan(d)]
            lo, hi = (float(np.quantile(d, .025)), float(np.quantile(d, .975))) if len(d) else (np.nan, np.nan)
            better = "lower" if k == "Brier" else "higher"
            sig.append({"run": m, "baseline": baseline, "metric": k, "value": full[m][k], "baseline_value": full[baseline][k],
                        "diff": full[m][k] - full[baseline][k], "ci_lo": lo, "ci_hi": hi,
                        "significant": bool(lo > 0 or hi < 0), "better_is": better})
    gtab = None
    if groups is not None:
        g = np.asarray(groups).astype(str)
        rows = []
        for v in sorted(set(g), key=lambda s: (0, float(s)) if s.replace(".", "", 1).isdigit() else (1, s)):
            m_ = g == v
            rows.append({"group": v, "rows": int(m_.sum()), "positives": int(Y[m_].sum()),
                         **{m: (average_precision_score(Y[m_], P[m][m_]) if 0 < Y[m_].sum() < m_.sum() else np.nan) for m in names}})
        gtab = pd.DataFrame(rows)
    rtab = None
    if regions is not None:
        rg = np.asarray(regions, dtype=object)
        rows = []
        for v in sorted(set(rg)):
            m_ = rg == v
            rec = {"region": v, "rows": int(m_.sum()), "positives": int(Y[m_].sum())}
            for m in names:
                yh = P[m] >= T[m]
                if str(v).startswith("FP"):
                    k_ = m_ & (Y == 0)
                    rec[f"{m}_FPR"] = float(yh[k_].mean()) if k_.any() else np.nan
                else:
                    k_ = m_ & (Y == 1)
                    rec[f"{m}_recall"] = float(yh[k_].mean()) if k_.any() else np.nan
            rows.append(rec)
        rtab = pd.DataFrame(rows)
    return tab, pd.DataFrame(sig), gtab, rtab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="name=test_pred[:val_pred],...")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--config", default="")
    ap.add_argument("--rows", default="", help="test rows (for groups and weakness regions)")
    ap.add_argument("--weakness", default="")
    ap.add_argument("--cluster_col", default="")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--title", default="A/B comparison on test")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    for f in ["comparison.md", "comparison.csv", "significance.csv"]:
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists, not overwriting")
    runs = {}
    for kv in a.runs.split(","):
        name, files = kv.split("=", 1)
        te, _, va = files.partition(":")
        runs[name] = (load_pred(te), load_pred(va) if va else None)
    base_te = runs[a.baseline][0]
    cluster = base_te[a.cluster_col].values if a.cluster_col else None
    groups = regions = None
    if a.config and a.rows:
        from schema import DataSpec, read_rows
        spec = DataSpec(a.config)
        rows = {spec.id(r): r for r in read_rows(a.rows, spec.fmt)}
        order = [rows[i] for i in base_te["id"].astype(str)]
        if spec.group_path:
            groups = [spec.group(r) for r in order]
        if a.weakness:
            from weakness import Types
            Tw = Types(a.weakness)
            spec._names = Tw.names
            regions = Tw.region(spec.matrix(order))
    tab, sig, gtab, rtab = compare(runs, a.baseline, a.boot, cluster, groups, regions)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "comparison.csv", index=False)
    sig.to_csv(out / "significance.csv", index=False)
    md = [f"# {a.title}", "", f"Baseline: {a.baseline}; paired bootstrap, {a.boot} draws"
          + (f", clusters = {a.cluster_col}" if a.cluster_col else "") + "; * = 95% interval excludes 0.", "",
          to_md(tab), ""]
    if len(sig):
        s = sig.assign(result=[f"{r.diff:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]{'*' if r.significant else ''}" for r in sig.itertuples()])
        md += ["## Difference vs baseline", "", to_md(s[["run", "metric", "value", "baseline_value", "result", "better_is"]]), ""]
    if gtab is not None:
        md += ["## AUPRC per group", "", to_md(gtab), ""]
    if rtab is not None:
        md += ["## Weakness regions (FN*: recall, higher is better; FP*: false-positive rate, lower is better)", "", to_md(rtab), ""]
    (out / "comparison.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
