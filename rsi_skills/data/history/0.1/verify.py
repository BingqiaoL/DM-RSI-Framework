"""Label-credibility verification of generated rows (CPU). Default filter: CLLM.

Methods (all score the arm's generated rows; see SKILL.md "Verification" for when to use which):
  cllm      CLLM (Seedat et al., ICML 2024). XGBoost (100 trees) trained on REAL rows only; confidence = mean over
            boosting iterations 1..99 of p(given label), aleatoric = mean p(1-p). hard = conf <= 0.2 and aleatoric <= 0.2
            (official `get_groups` defaults) -> discard. We cross-fit: real rows (training rows + diagnosis pool) are split
            into K folds by hash(id); a generated row takes the fold of its seed (provenance.seed_id) and is scored by the
            model that never saw that fold. The reference model must NOT be the model being repaired (C0): it would
            reject exactly the failures we target.
  cleanlab  Confident Learning (Northcutt et al., JAIR 2021): cleanlab.filter.find_label_issues on K-fold out-of-fold
            XGBoost probabilities over the arm's actual training set (training rows + generated rows).
  aum       Area Under the Margin (Pleiss et al., NeurIPS 2020), `aum` package (as wrapped by H-CAT): MLP trained on the
            arm's training set with N/(c+1) real rows relabelled to a fake class; threshold = 99th pct of their AUM.
  dataiq    Data-IQ (Seedat et al., NeurIPS 2022) via H-CAT's DataIQ_MAPS_Torch on the same MLP (no fake class);
            hard = same thresholds as CLLM.
  Learnability (before generation): `learnability()` applies the CLLM reference to the real failure rows themselves
  (overall, per failure cluster, and for the seeds each arm actually used).

Known limitation (C1 / M1): a SMOTE row is scored by the model that did not see its SEED's fold; its interpolation
PARTNER (provenance.partner_id) may be in that model's training folds, so SMOTE rows look slightly easier than they
would under a fully leak-free split. LLM arms (one seed per row) and C2 (real rows) are not affected.

The CLLM scoring re-implements the official Curator (third_party/CLLM/src/cllm/curation.py, Apache-2.0) in numpy;
tests/test_skill.py checks it matches the official class when third_party/CLLM is present.

CLI (one arm):
  python verify.py --train_rows train_sub40k.jsonl --pool_rows pool.jsonl --arm_dir ARMS/M2 --arm_file synthetic_full.jsonl
         --methods cllm,cleanlab,aum,dataiq --filter cllm --out OUT/M2
Writes OUT/flags.jsonl (per generated row), OUT/verified.jsonl (rows kept by --filter, training-row format),
OUT/removed_ids.txt, OUT/verify_summary.json. Refuses to overwrite them unless --overwrite.

Sub-commands:
  python verify.py learnability --train_rows T --pool_rows P --failures failures.jsonl [--clusters clusters.json]
         [--arms_dir ARMS --arms C1:synthetic,M2:synthetic_full] --out OUT/learnability.json
      CLLM groups of the REAL failure rows: per kind (FN / FP), per failure cluster, per arm (seeds actually used).
      A cluster / kind with a high "hard" share conflicts with the labels of similar real rows: do not target it.
  python verify.py control --rows ARMS/M2/synthetic_full.jsonl --removed OUT/M2/removed_ids.txt --out OUT/M2
      Random-removal control for the filter: drops the same number of rows PER LABEL as the filter did, at random
      (fixed seed). Writes OUT/control_random.jsonl and OUT/control_random_removed_ids.txt. Training on it tells
      whether a gain comes from WHICH rows were removed or just from adding fewer rows.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

import featurize

HERE = Path(__file__).resolve().parent
K = 5
TH = 0.2


# ---------------- helpers ----------------
def read(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def label(r):
    return int(r["meta"]["y"])


def fold_of(s, k=K):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % k


def xgb(seed=0, n_estimators=100):
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=8)


def load_provenance(arm_dir):
    prov = {}
    for p in [Path(arm_dir) / "provenance.jsonl", Path(arm_dir) / "topup" / "provenance.jsonl"]:
        if p.exists():
            for d in read(p):
                prov[d["id"]] = d
    return prov


# ---------------- CLLM ----------------
def cllm_dynamics(model, X, y, nest=100):
    """Official Curator: gold-label probability at iterations 1..nest-1; returns (confidence, aleatoric)."""
    P = np.stack([model.predict_proba(X, iteration_range=(0, i))[:, 1] for i in range(1, nest)], axis=1)
    gold = np.where(y[:, None] == 1, P, 1 - P)
    return gold.mean(1), (gold * (1 - gold)).mean(1)


def groups(conf, al, th=TH):
    g = np.full(len(conf), "ambiguous", dtype=object)
    g[(conf >= 1 - th) & (al <= th)] = "easy"
    g[(conf <= th) & (al <= th)] = "hard"
    return g


class CLLMReference:
    """K cross-fitted XGBoost models on real rows; score(X, y, fold) uses the model that did not see `fold`."""

    def __init__(self, X_real, y_real, ids_real, k=K):
        self.k = k
        self.fold_real = np.array([fold_of(i, k) for i in ids_real])
        self.models = []
        for f in range(k):
            m = xgb(seed=f)
            m.fit(X_real[self.fold_real != f], y_real[self.fold_real != f])
            self.models.append(m)
        self.X_real, self.y_real = X_real, y_real

    def score(self, X, y, folds):
        conf, al = np.zeros(len(y)), np.zeros(len(y))
        for f in range(self.k):
            s = folds == f
            if s.any():
                conf[s], al[s] = cllm_dynamics(self.models[f], X[s], y[s])
        return conf, al

    def score_real(self):
        return self.score(self.X_real, self.y_real, self.fold_real)


def _shares(g, sel):
    """Shares of easy / ambiguous / hard among g[sel]; None (not nan) when the selection is empty."""
    sel = np.asarray(sel, dtype=int)
    if len(sel) == 0:
        return {"n": 0, "easy": None, "ambiguous": None, "hard": None}
    return {"n": int(len(sel)), **{x: float(np.mean(g[sel] == x)) for x in ["easy", "ambiguous", "hard"]}}


def learnability(ref, ids_real, failures, clusters=None, arm_seeds=None):
    """Before generation: CLLM groups of the real failure rows (out-of-fold), overall and per kind.
    clusters: optional clusters.json dict (gen_llm.cluster_failures) -> out["clusters"][FN0, FN1, ...].
    arm_seeds: optional {arm: [(seed_id, label of the generated row), ...]} -> out["arm_seeds"][arm][label] with the
    hard share of the seeds, weighted by generated rows ("hard") and over distinct seeds ("hard_unique_seeds").
    """
    conf, al = ref.score_real()
    g = groups(conf, al)
    idx = {i: n for n, i in enumerate(ids_real)}
    out = {}
    for kind in sorted({r["_diag"]["kind"] for r in failures}):
        sel = [idx[r["id"]] for r in failures if r["_diag"]["kind"] == kind and r["id"] in idx]
        out[kind] = {**_shares(g, sel), "mean_conf": float(conf[sel].mean()) if sel else None}
    for yy, nm in [(1, "all_real_y1"), (0, "all_real_y0")]:
        out[nm] = _shares(g, np.where(ref.y_real == yy)[0])
    if clusters:
        out["clusters"] = {}
        for kind in ["FN", "FP"]:
            ck = clusters.get(kind)
            if not ck:
                continue
            for gi, grp in enumerate(ck["groups"]):
                frs = [failures[ck["index"][j]] for j in grp["members"]]
                sel = [idx[r["id"]] for r in frs if r["id"] in idx]
                out["clusters"][f"{kind}{gi}"] = {**_shares(g, sel), "mean_conf": float(conf[sel].mean()) if sel else None,
                                                  "pattern": grp.get("pattern", "")}
    if arm_seeds:
        out["arm_seeds"] = {}
        for arm, pairs in arm_seeds.items():
            out["arm_seeds"][arm] = {}
            for lab in sorted({l for _, l in pairs}):
                sids = [s for s, l in pairs if l == lab and s in idx]
                sh = _shares(g, [idx[s] for s in sids])
                sh["n_rows_without_real_seed"] = sum(1 for s, l in pairs if l == lab and s not in idx)
                sh["n_unique_seeds"] = len(set(sids))
                sh["hard_unique_seeds"] = _shares(g, [idx[s] for s in sorted(set(sids))])["hard"]
                out["arm_seeds"][arm][str(lab)] = sh
    return out, g


def random_control(rows, removed_ids, seed=0):
    """Keep-mask that drops, at random, as many rows PER LABEL as `removed_ids` does (the filter's removal)."""
    removed_ids = set(removed_ids)
    y = np.array([label(r) for r in rows])
    was_removed = np.array([r["id"] in removed_ids for r in rows])
    assert was_removed.sum() == len(removed_ids), "removed ids must all be ids of `rows`"
    rng = np.random.default_rng(seed)
    keep = np.ones(len(rows), bool)
    for lab in sorted(set(y.tolist())):
        ix = np.where(y == lab)[0]
        keep[rng.choice(ix, int(was_removed[ix].sum()), replace=False)] = False
    return keep


# ---------------- training-set methods ----------------
def cleanlab_flags(X, y, folds):
    from cleanlab.filter import find_label_issues
    oof = np.zeros((len(y), 2))
    for f in range(K):
        m = xgb(seed=f)
        m.fit(X[folds != f], y[folds != f])
        oof[folds == f] = m.predict_proba(X[folds == f])
    return find_label_issues(labels=y, pred_probs=oof)


def _train_mlp(Z, y, n_cls, epochs, seed, track=None, aum_calc=None):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    Xt, yt, ids = torch.tensor(Z, dtype=torch.float32), torch.tensor(y, dtype=torch.int64), torch.arange(len(y))
    net = nn.Sequential(nn.Linear(Z.shape[1], 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, n_cls))
    opt, lossf = torch.optim.Adam(net.parameters(), lr=1e-3), nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(y), generator=g)
        for b in range(0, len(y), 256):
            i = perm[b:b + 256]
            out = net(Xt[i])
            loss = lossf(out, yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if aum_calc is not None:
                aum_calc.update(out.detach(), yt[i], ids[i].numpy())
        if track is not None:
            track.on_epoch_end(net=net, device="cpu")


class _Loader:
    def __init__(self, Z, y, bs=4096):
        import torch
        self.X, self.y, self.bs = torch.tensor(Z, dtype=torch.float32), torch.tensor(y, dtype=torch.int64), bs

    def __iter__(self):
        for b in range(0, len(self.y), self.bs):
            yield self.X[b:b + self.bs], None, self.y[b:b + self.bs], None


def aum_flags(Z, y, n_real, epochs=20, seed=0):
    """Threshold samples drawn from the first n_real (real) rows only. Returns (flag, aum, is_threshold_sample)."""
    import pandas as pd
    from aum import AUMCalculator
    rng = np.random.default_rng(seed)
    thr_idx = rng.choice(n_real, size=len(y) // 3, replace=False)
    y_aum = y.copy()
    y_aum[thr_idx] = 2
    with tempfile.TemporaryDirectory() as td:
        calc = AUMCalculator(td, compressed=True)
        _train_mlp(Z, y_aum, 3, epochs, seed, aum_calc=calc)
        calc.finalize()
        df = pd.read_csv(os.path.join(td, "aum_values.csv")).set_index("sample_id")
    aum = df.loc[np.arange(len(y)), "aum"].values
    is_thr = np.zeros(len(y), bool)
    is_thr[thr_idx] = True
    thr = np.percentile(aum[is_thr], 99)
    return (aum < thr) & ~is_thr, aum, is_thr


def dataiq_hard(Z, y, epochs=20, seed=0):
    spec = importlib.util.spec_from_file_location("hcat_du", HERE.parents[1] / "third_party/H-CAT/src/data_uncertainty.py")
    du = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(du)
    track = du.DataIQ_MAPS_Torch(dataloader=_Loader(Z, y), sparse_labels=True)
    _train_mlp(Z, y, 2, epochs, seed, track=track)
    return groups(track.confidence, track.aleatoric) == "hard"


# ---------------- one arm ----------------
METHODS = ("cllm", "cleanlab", "aum", "dataiq")


def check_filter(filt, methods):
    bad = [m for m in methods if m not in METHODS]
    if bad:
        raise SystemExit(f"unknown method(s) {bad}; choose from {list(METHODS)}")
    if filt and filt not in methods:
        raise SystemExit(f"--filter {filt} is not among --methods {list(methods)}: add it to --methods, "
                         "or pass --filter '' to keep every row")


def refuse_overwrite(out_dir, overwrite=False,
                     files=("flags.jsonl", "verified.jsonl", "removed_ids.txt", "verify_summary.json")):
    have = [f for f in files if (Path(out_dir) / f).exists()]
    if have and not overwrite:
        raise SystemExit(f"{out_dir} already has {have}; not overwriting (use a new --out, or --overwrite)")


def summarize(ya, flags, keep, filt, cllm_group=None):
    flags = {m: np.asarray(v, dtype=bool) for m, v in flags.items()}
    summ = {"n": len(ya), "label_counts": {str(k): v for k, v in Counter(ya.tolist()).items()}, "filter": filt,
            "kept": int(keep.sum()), "removed": int((~keep).sum()),
            "removed_by_label": {str(k): v for k, v in Counter(ya[~keep].tolist()).items()},
            "flag_rate": {m: float(v.mean()) for m, v in flags.items()},
            "flag_rate_by_label": {m: {str(l): float(v[ya == l].mean()) for l in sorted(set(ya.tolist()))} for m, v in flags.items()}}
    if cllm_group is not None:
        summ["cllm_groups"] = {x: float(np.mean(cllm_group == x)) for x in ["easy", "ambiguous", "hard"]}
    m = list(flags)
    summ["jaccard"] = {f"{m[i]}-{m[j]}": (float((flags[m[i]] & flags[m[j]]).sum() / (flags[m[i]] | flags[m[j]]).sum())
                                         if (flags[m[i]] | flags[m[j]]).any() else None)
                       for i in range(len(m)) for j in range(i + 1, len(m))}
    return summ


def verify_arm(train_rows, pool_rows, arm_rows, prov, methods=("cllm",), filt="cllm", epochs=20, ref=None, names=None):
    check_filter(filt, methods)
    names = names or featurize.feature_names(train_rows[0])
    Xa, ya = featurize.to_matrix(arm_rows, names), np.array([label(r) for r in arm_rows])
    seeds = [prov.get(r["id"], {}).get("seed_id", r["id"]) for r in arm_rows]
    fa = np.array([fold_of(s) for s in seeds])
    flags, extra = {}, {}
    if "cllm" in methods:
        if ref is None:
            real = train_rows + pool_rows
            ref = CLLMReference(featurize.to_matrix(real, names), np.array([label(r) for r in real]), [r["id"] for r in real])
        conf, al = ref.score(Xa, ya, fa)
        g = groups(conf, al)
        flags["cllm"] = g == "hard"
        extra.update(cllm_group=g, cllm_conf=conf, cllm_aleatoric=al)
    if {"cleanlab", "aum", "dataiq"} & set(methods):
        Xs, ys = featurize.to_matrix(train_rows, names), np.array([label(r) for r in train_rows])
        fs = np.array([fold_of(r["id"]) for r in train_rows])
        X, y, f = np.vstack([Xs, Xa]), np.concatenate([ys, ya]), np.concatenate([fs, fa])
        n = len(ys)
        if "cleanlab" in methods:
            flags["cleanlab"] = cleanlab_flags(X, y, f)[n:]
        Z = (X - X.mean(0)) / (X.std(0) + 1e-8)
        if "aum" in methods:
            fl, aum, _ = aum_flags(Z, y, n, epochs)
            flags["aum"], extra["aum_value"] = fl[n:], aum[n:]
        if "dataiq" in methods:
            flags["dataiq"] = dataiq_hard(Z, y, epochs)[n:]
    keep = ~flags[filt] if filt else np.ones(len(ya), bool)
    summ = summarize(ya, flags, keep, filt, extra.get("cllm_group"))
    per_row = []
    for n_, r in enumerate(arm_rows):
        d = {"id": r["id"], "y": int(ya[n_]), "seed_id": seeds[n_], "kept": bool(keep[n_])}
        for k, v in flags.items():
            d[k] = bool(v[n_])
        for k in ["cllm_group", "cllm_conf", "cllm_aleatoric", "aum_value"]:
            if k in extra:
                d[k] = extra[k][n_] if isinstance(extra[k][n_], str) else float(extra[k][n_])
        per_row.append(d)
    return keep, summ, per_row, ref


def main_learnability(argv):
    ap = argparse.ArgumentParser(prog="verify.py learnability")
    ap.add_argument("--train_rows", required=True)
    ap.add_argument("--pool_rows", required=True)
    ap.add_argument("--failures", required=True)
    ap.add_argument("--clusters", default="")
    ap.add_argument("--arms_dir", default="")
    ap.add_argument("--arms", default="", help="C1:synthetic,M2:synthetic_full (file stem per arm)")
    ap.add_argument("--out", required=True, help="learnability.json")
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists, not overwriting")
    train, pool = read(a.train_rows), read(a.pool_rows)
    names = featurize.feature_names(train[0])
    real = train + pool
    ref = CLLMReference(featurize.to_matrix(real, names), np.array([label(r) for r in real]), [r["id"] for r in real])
    res = learnability_report(ref, [r["id"] for r in real], read(a.failures), a.clusters, a.arms_dir, a.arms)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "clusters"}, ensure_ascii=False))
    for c, v in res.get("clusters", {}).items():
        print(c, "n", v["n"], "hard", v["hard"])


def arm_seed_pairs(arms_dir, arms):
    """{arm: [(seed_id, label), ...]} for 'C1:synthetic,M2:synthetic_full'."""
    out = {}
    for spec in [x for x in arms.split(",") if x]:
        arm, fn = spec.split(":")
        adir = Path(arms_dir) / arm
        prov = load_provenance(adir)
        out[arm] = [(prov.get(r["id"], {}).get("seed_id", r["id"]), label(r)) for r in read(adir / f"{fn}.jsonl")]
    return out


def learnability_report(ref, ids_real, failures, clusters_path="", arms_dir="", arms=""):
    cl = json.loads(Path(clusters_path).read_text()) if clusters_path else None
    seeds = arm_seed_pairs(arms_dir, arms) if arms_dir and arms else None
    res, _ = learnability(ref, ids_real, failures, cl, seeds)
    res["_about"] = {"reference": f"XGBoost x{ref.k} cross-fitted on real rows (training rows + diagnosis pool)",
                     "hard": f"confidence <= {TH} and aleatoric <= {TH}", "n_real": len(ids_real)}
    return res


def main_control(argv):
    ap = argparse.ArgumentParser(prog="verify.py control")
    ap.add_argument("--rows", required=True, help="the unfiltered arm file the filter was applied to")
    ap.add_argument("--removed", required=True, help="removed_ids.txt written by the filter")
    ap.add_argument("--out", required=True, help="directory")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    refuse_overwrite(out, files=("control_random.jsonl", "control_random_removed_ids.txt"))
    rows = read(a.rows)
    removed = [l.strip() for l in open(a.removed) if l.strip()]
    keep = random_control(rows, removed, a.seed)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "control_random.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r, k in zip(rows, keep) if k)
    drop = [r["id"] for r, k in zip(rows, keep) if not k]
    (out / "control_random_removed_ids.txt").write_text("".join(i + "\n" for i in drop))
    y = np.array([label(r) for r in rows])
    print(json.dumps({"rows": len(rows), "kept": int(keep.sum()), "removed": len(drop), "seed": a.seed,
                      "removed_by_label": {str(k): v for k, v in Counter(y[~keep].tolist()).items()},
                      "overlap_with_filter": len(set(drop) & set(removed))}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_rows", required=True)
    ap.add_argument("--pool_rows", required=True)
    ap.add_argument("--arm_dir", required=True)
    ap.add_argument("--arm_file", default="synthetic.jsonl")
    ap.add_argument("--methods", default="cllm")
    ap.add_argument("--filter", default="cllm")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    check_filter(a.filter or None, a.methods.split(","))
    refuse_overwrite(out, a.overwrite)
    out.mkdir(parents=True, exist_ok=True)
    train, pool = read(a.train_rows), read(a.pool_rows)
    arm = read(Path(a.arm_dir) / a.arm_file)
    keep, summ, per_row, _ = verify_arm(train, pool, arm, load_provenance(a.arm_dir), a.methods.split(","), a.filter or None, a.epochs)
    summ.update(arm_dir=str(a.arm_dir), arm_file=a.arm_file, methods=a.methods.split(","))
    with open(out / "flags.jsonl", "w") as f:
        for d in per_row:
            f.write(json.dumps(d) + "\n")
    with open(out / "verified.jsonl", "w") as f:
        for r, k in zip(arm, keep):
            if k:
                f.write(json.dumps(r) + "\n")
    (out / "removed_ids.txt").write_text("".join(r["id"] + "\n" for r, k in zip(arm, keep) if not k))
    (out / "verify_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "learnability":
        main_learnability(sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] == "control":
        main_control(sys.argv[2:])
    else:
        main()
