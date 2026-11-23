"""A/B comparison of models retrained with and without generated data, on their score files only.

* ``dgen compare``: on VAL. Use it to choose between recipes; the val numbers are optimistic (the checkpoint of
  each model was also chosen on val), so they rank recipes but do not estimate the gain.
* ``dgen final-test``: on TEST, once per run, after the user approves; the only unbiased estimate.
Paired bootstrap: the same resampled rows for every model, stratified by step when the score files have a step column
(as in crypto-fraud-detection eval_decisions.py). F1 uses each model's own F1-optimal threshold on val (on val itself
that is an oracle threshold, reported as f1_val_oracle).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from dgen.data import best_threshold

HIGHER = {"auprc": True, "auroc": True, "f1": True, "precision": True, "recall": True, "brier": False, "ece": False}


def ece(y, p, bins=15):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def metrics(y, p, thr) -> dict:
    yh = p >= thr
    tp = int((yh & (y == 1)).sum())
    pr, rc = tp / max(1, int(yh.sum())), tp / max(1, int(y.sum()))
    two = 0 < y.sum() < len(y)
    return {"auprc": float(average_precision_score(y, p)) if two else float("nan"),
            "auroc": float(roc_auc_score(y, p)) if two else float("nan"),
            "f1": 2 * pr * rc / max(1e-12, pr + rc), "precision": pr, "recall": rc,
            "brier": float(np.mean((p - y) ** 2)), "ece": ece(y, p)}


def align(runs: dict, baseline: str) -> tuple[np.ndarray, dict, pd.DataFrame]:
    base = runs[baseline]
    ids = base["id"].values
    P = {}
    for k, df in runs.items():
        d = df.set_index("id")
        if set(d.index) != set(ids):
            raise ValueError(f"{k}: ids differ from the baseline {baseline}")
        d = d.loc[ids]
        if not (d["y"].values == base["y"].values).all():
            raise ValueError(f"{k}: labels differ from the baseline")
        P[k] = d["p"].values.astype(float)
    return base["y"].values.astype(int), P, base


def compare(runs: dict, baseline: str, thr: dict, *, metrics_list=("auprc", "auroc", "f1", "brier"), strata=None,
            reps=1000, seed=20261121, level=0.95, regions=None) -> dict:
    """runs: {key: score df (id, y, p[, step])}; thr: {key: threshold}. Returns tables as records."""
    Y, P, base = align(runs, baseline)
    full = {k: metrics(Y, P[k], thr[k]) for k in P}
    st = [np.arange(len(Y))] if strata is None else [np.where(strata == s)[0] for s in np.unique(strata)]
    rng = np.random.default_rng(seed)
    B = {k: {m: np.empty(reps) for m in metrics_list} for k in P}
    for r in range(reps):
        ix = np.concatenate([rng.choice(s, len(s)) for s in st])
        for k in P:
            mm = metrics(Y[ix], P[k][ix], thr[k])
            for m in metrics_list:
                B[k][m][r] = mm[m]
    a = (1 - level) / 2
    diffs = []
    for k in P:
        if k == baseline:
            continue
        for m in metrics_list:
            d = B[k][m] - B[baseline][m]
            d = d[np.isfinite(d)]
            lo, hi = (float(np.quantile(d, a)), float(np.quantile(d, 1 - a))) if len(d) else (None, None)
            better = (lo is not None) and ((lo > 0) if HIGHER[m] else (hi < 0))
            worse = (lo is not None) and ((hi < 0) if HIGHER[m] else (lo > 0))
            diffs.append({"run": k, "metric": m, "value": full[k][m], "baseline": full[baseline][m],
                          "diff": full[k][m] - full[baseline][m], "lo": lo, "hi": hi,
                          "p_better": float(np.mean(d > 0) if HIGHER[m] else np.mean(d < 0)) if len(d) else None,
                          "significant_better": bool(better), "significant_worse": bool(worse)})
    out = {"n": int(len(Y)), "n_pos": int(Y.sum()), "baseline": baseline,
           "table": [{"run": k, "threshold": thr[k], **full[k]} for k in P], "diffs": diffs}
    if "step" in base.columns:
        g = base["step"].values
        out["per_step"] = [{"step": int(s), "rows": int((g == s).sum()), "pos": int(Y[g == s].sum()),
                            **{k: (float(average_precision_score(Y[g == s], P[k][g == s]))
                                   if 0 < Y[g == s].sum() < (g == s).sum() else None) for k in P}} for s in np.unique(g)]
    if "post43" in base.columns:
        post = base["post43"].values.astype(bool)
        out["subsets"] = [{"subset": n, **{k: metrics(Y[m], P[k][m], thr[k])["auprc"] for k in P}}
                          for n, m in (("pre43", ~post), ("post43", post)) if m.any() and 0 < Y[m].sum() < m.sum()]
    if regions is not None:
        rg = np.asarray(regions, dtype=object)
        rows = []
        for v in sorted(set(rg)):
            m = rg == v
            fp_region = str(v).startswith("FP")
            k_ = m & (Y == (0 if fp_region else 1))
            rows.append({"region": v, "rows": int(m.sum()), "pos": int(Y[m].sum()),
                         "measure": "FPR (lower better)" if fp_region else "recall (higher better)",
                         **{k: (float((P[k][k_] >= thr[k]).mean()) if k_.any() else None) for k in P}})
        out["regions"] = rows
    return out


def thresholds(val_runs: dict) -> dict:
    return {k: best_threshold(df["y"].values.astype(int), df["p"].values.astype(float)) for k, df in val_runs.items()}


def to_markdown(res: dict, title: str, note: str = "") -> str:
    from dgen.diagnose import _table
    L = [f"# {title}", "", f"- rows {res['n']:,} (positives {res['n_pos']:,}); baseline **{res['baseline']}**", *( [f"- {note}"] if note else []), ""]
    L += _table(pd.DataFrame(res["table"]))
    if res["diffs"]:
        d = pd.DataFrame(res["diffs"])
        d["result"] = [f"{r.diff:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]" + (" better*" if r.significant_better else " worse*" if r.significant_worse else "")
                       if r.lo is not None else f"{r.diff:+.4f}" for r in d.itertuples()]
        L += ["", "## Paired difference vs baseline (95% CI; * = interval excludes 0)", ""]
        L += _table(d[["run", "metric", "value", "baseline", "result", "p_better"]])
    for k, name in (("subsets", "AUPRC pre / post step 43"), ("per_step", "AUPRC per step"), ("regions", "Weakness regions")):
        if res.get(k):
            L += ["", f"## {name}", ""] + _table(pd.DataFrame(res[k]))
    return "\n".join(L) + "\n"
