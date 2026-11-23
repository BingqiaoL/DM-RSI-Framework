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
  Learnability (before generation): `learnability()` applies the CLLM reference to the real failure rows themselves.

The CLLM scoring re-implements the official Curator (third_party/CLLM/src/cllm/curation.py, Apache-2.0) in numpy;
tests/test_skill.py checks it matches the official class when third_party/CLLM is present.

CLI (one arm):
  python verify.py --train_rows train_sub40k.jsonl --pool_rows pool.jsonl --arm_dir ARMS/M2 --arm_file synthetic_full.jsonl
         --methods cllm,cleanlab,aum,dataiq --filter cllm --out OUT/M2
Writes OUT/flags.jsonl (per generated row), OUT/verified.jsonl (rows kept by --filter, training-row format),
OUT/removed_ids.txt, OUT/verify_summary.json.
"""
import argparse
import hashlib
import importlib.util
import json
import os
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


def learnability(ref, ids_real, failures):
    """Before generation: CLLM groups of the real failure rows (out-of-fold), overall and per kind."""
    conf, al = ref.score_real()
    g = groups(conf, al)
    idx = {i: n for n, i in enumerate(ids_real)}
    out = {}
    for kind in sorted({r["_diag"]["kind"] for r in failures}):
        sel = [idx[r["id"]] for r in failures if r["_diag"]["kind"] == kind and r["id"] in idx]
        out[kind] = {"n": len(sel), **{x: float(np.mean(g[sel] == x)) for x in ["easy", "ambiguous", "hard"]}}
    for yy, nm in [(1, "all_real_y1"), (0, "all_real_y0")]:
        out[nm] = {x: float(np.mean(g[ref.y_real == yy] == x)) for x in ["easy", "ambiguous", "hard"]}
    return out, g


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
    a = ap.parse_args()
    out = Path(a.out)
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
    main()
