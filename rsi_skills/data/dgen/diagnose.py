"""Failures of the model on the diagnosis pool, their weakness types, and rule-based findings.

The findings are prompts for the agent, not conclusions: reference/diagnosis_playbook.md maps each one to the
recipes worth trying. Nothing here reads val or test labels except the val scores used for the threshold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def failures(spec, rows, p, thr, n_ok=2000, seed=0):
    """rows of the pool + their scores -> (failure rows with _diag, correctly predicted reference rows, summary)."""
    y = np.array([spec.y(r) for r in rows])
    fn, fp = (y == 1) & (p < thr), (y == 0) & (p >= thr)
    fails = []
    for i in np.where(fn | fp)[0]:
        r = dict(rows[i])
        r["_diag"] = {"p": float(p[i]), "kind": "FN" if fn[i] else "FP", "thr": float(thr)}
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
    two = 0 < y.sum() < len(y)
    s = {"threshold": float(thr), "rows": int(len(y)), "positives": int(y.sum()),
         "auprc": float(average_precision_score(y, p)) if two else None,
         "auroc": float(roc_auc_score(y, p)) if two else None,
         "TP": int(((y == 1) & (p >= thr)).sum()), "FN": int(fn.sum()), "FP": int(fp.sum()),
         "TN": int(((y == 0) & (p < thr)).sum()),
         "FN_confident": int((fn & (p < 0.1 * thr)).sum()), "FP_confident": int((fp & (p >= max(0.9, thr))).sum()),
         "errors_near_threshold": int(((fn | fp) & (np.abs(p - thr) < 0.05)).sum())}
    if spec.group_path:
        g = np.array([str(spec.group(r)) for r in rows])
        s["by_group"] = [{"group": k, "rows": int((g == k).sum()), "positives": int(((g == k) & (y == 1)).sum()),
                          "FN": int(((g == k) & fn).sum()), "FP": int(((g == k) & fp).sum())}
                         for k in sorted(set(g), key=_natural)]
    return fails, ok, s


def _natural(s):
    try:
        return (0, float(s))
    except ValueError:
        return (1, s)


def findings(summ: dict, W: dict, learn: dict | None) -> list[dict]:
    F = []
    err = summ["FN"] + summ["FP"]
    if err < 100:
        F.append({"issue": "few_failures", "evidence": f"{err} failures in {summ['rows']} pool rows",
                  "try": "results will be noisy: prefer `hard` (real failures) and small n; or enlarge the pool"})
    conf = summ["FN_confident"] + summ["FP_confident"]
    if err and conf > 0.3 * err:
        F.append({"issue": "confident_errors", "evidence": f"{summ['FN_confident']} FN with p < 0.1*thr, "
                                                          f"{summ['FP_confident']} FP with p >= 0.9; {conf / err:.0%} of all errors",
                  "try": "the score is wrong, not the threshold: targeted generation for these types; check their labels "
                         "(learnability) before generating; report the ids to the training owner"})
    if err and summ["errors_near_threshold"] > 0.5 * err:
        F.append({"issue": "errors_near_threshold", "evidence": f"{summ['errors_near_threshold'] / err:.0%} of errors within 0.05 of the threshold",
                  "try": "rows near the decision boundary: `borderline`; also a Decision Policy "
                         "question (abstain band / second stage), hand it over"})
    if summ["FN"] > 3 * max(summ["FP"], 1):
        F.append({"issue": "misses_dominate", "evidence": f"FN {summ['FN']} vs FP {summ['FP']}",
                  "try": "target.kinds: [FN] (adding positives); watch the false-positive rate in the A/B"})
    elif summ["FP"] > 3 * max(summ["FN"], 1):
        F.append({"issue": "false_alarms_dominate", "evidence": f"FP {summ['FP']} vs FN {summ['FN']}",
                  "try": "target.kinds: [FP] (adding negatives that look positive): `hard`, or external (LLM) FP rows"})
    if summ.get("by_group"):
        tot = max(1, err)
        top = max(summ["by_group"], key=lambda g: g["FN"] + g["FP"])
        share = (top["FN"] + top["FP"]) / tot
        if share > 0.4 and len(summ["by_group"]) > 2:
            F.append({"issue": "group_concentration", "evidence": f"group {top['group']} holds {share:.0%} of the failures",
                      "try": "check that group for a shift or label change before generating; report per-group results in the A/B"})
    if learn:
        for k, d in (learn.get("by_type") or {}).items():
            if k != "other" and d["hard"] is not None and d["hard"] > 0.3 and d["n"] >= 20:
                F.append({"issue": "unlearnable_type", "evidence": f"{k}: {d['hard']:.0%} of its {d['n']} real failures conflict "
                                                                    "with the labels of similar real rows (CLLM hard)",
                          "try": f"do not target {k} with synthetic rows (they will be filtered or hurt); "
                                 "target.skip_hard_share: 0.3, or `hard` only; report possible label noise to the data owner"})
    hard_types = {f["evidence"].split(":")[0] for f in F if f["issue"] == "unlearnable_type"}
    for t in W["types"]:
        if t["size"] < 30:
            F.append({"issue": "small_type", "evidence": f"{t['key']} has {t['size']} failures",
                      "try": "few seeds: generated rows will be near copies; leave it to `hard`, or a small external (LLM) batch"})
        if t["signature"] and abs(t["signature"][0]["diff_sd"]) > 1.5 and t["key"] not in hard_types:
            s = t["signature"][0]
            F.append({"issue": "distinct_pattern", "evidence": f"{t['key']}: {s['feature']} median {s['median_type']:.4g} "
                                                                f"vs {s['median_correct']:.4g} in correct rows ({s['diff_sd']:+.1f} sd)",
                      "try": f"a pattern the training data lacks: external (LLM, M3 pattern-guided) rows of type {t['key']}, "
                          "or `hard` with target.types: [" + t["key"] + "]"})
    return F


def _table(df: pd.DataFrame) -> list[str]:
    f = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)  # noqa: E731
    return ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] + \
           ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)]


def to_markdown(summ: dict, W: dict, learn: dict | None, F: list[dict], fails: list, spec, title: str) -> str:
    L = [f"# Diagnosis: {title}", "", "## Overall (diagnosis pool)", ""]
    keys = ["rows", "positives", "threshold", "auprc", "auroc", "TP", "FN", "FP", "TN", "FN_confident", "FP_confident",
            "errors_near_threshold"]
    L += _table(pd.DataFrame([{k: summ.get(k) for k in keys}]))
    L += ["", "## Findings", ""]
    L += [f"- **{f['issue']}**: {f['evidence']}. Try: {f['try']}" for f in F] or ["- none triggered"]
    L += ["", "## Weakness types", "", "Signature: features whose median differs most from correctly predicted rows of the "
          "same label (difference in sd; medians in original units). hard = CLLM hard share of the real failures.", ""]
    hard = (learn or {}).get("by_type", {})
    rows = []
    for t in W["types"]:
        sig = "; ".join(f"{s['feature']} {s['median_type']:.4g} vs {s['median_correct']:.4g} ({s['diff_sd']:+.1f})"
                        for s in t["signature"][:3])
        h = hard.get(t["key"], {}).get("hard")
        rows.append({"type": t["key"], "size": t["size"], "share_of_kind": t["share_of_kind"], "mean_p": t["mean_p"],
                     "hard": "—" if h is None else f"{h:.0%}", "signature": sig})
    L += _table(pd.DataFrame(rows)) if rows else ["- no failures"]
    if learn:
        L += ["", "## Learnability by kind (CLLM groups of the real failures)", ""]
        L += _table(pd.DataFrame([{"kind": k, **v} for k, v in learn["by_kind"].items()]))
    if summ.get("by_group"):
        L += ["", "## Per group", ""] + _table(pd.DataFrame(summ["by_group"]))
    for kind, name, asc in [("FN", "Most confident false negatives", True), ("FP", "Most confident false positives", False)]:
        fr = sorted([r for r in fails if r["_diag"]["kind"] == kind], key=lambda r: r["_diag"]["p"], reverse=not asc)[:10]
        if fr:
            L += ["", f"## {name}", ""] + _table(pd.DataFrame([{"id": spec.id(r), "p": r["_diag"]["p"],
                                                                 **({"group": spec.group(r)} if spec.group_path else {})} for r in fr]))
    return "\n".join(L) + "\n"
