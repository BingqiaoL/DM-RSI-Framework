"""Step 4 - quality checks and filtering of generated rows.

Checks (per generated row unless noted). `checks` chooses which run, `filter` which of them REMOVE rows:
  rules             violates a constraint of the config (spec.check)                           -> removable
  dedup             duplicate of another generated row, of a val / test row (leak), or - for synthetic methods -
                    an unchanged copy of a real row (e.g. an LLM variant equal to its seed)            -> removable
                    ("hard" rows are real by design: being equal to a real row is only counted)
  distance          distance to the nearest real row of the same label, in units of the typical real-to-real
                    nearest-neighbour distance; > p99 of real is flagged "far" (implausible)  -> removable
  discriminability  (set level) cross-validated AUC of a classifier telling generated from real rows of the same
                    labels; 0.5 = indistinguishable, > 0.9 = clearly different                 -> report only
  cllm              CLLM label check (Seedat et al., ICML 2024): a boosted-tree reference model trained on REAL rows
                    only, K-fold cross-fitted by hash(id); a generated row is scored by the model that did not see
                    its seed. confidence = mean p(given label) over boosting iterations, aleatoric = mean p(1-p);
                    hard (conf <= 0.2 and aleatoric <= 0.2) = the label conflicts with similar real rows -> removable
  cleanlab          Confident Learning (Northcutt et al., JAIR 2021), if the package is installed: out-of-fold
                    probabilities on real + generated rows, cleanlab.filter.find_label_issues  -> removable
Never use the model being repaired as the CLLM reference: it would reject exactly the failures being targeted.
learnability: the CLLM groups of the REAL failure rows (per kind and weakness type), before generating anything.
A type whose real failures are mostly "hard" conflicts with the labels of similar real rows: do not target it.

Writes OUT/flags.jsonl, OUT/verified.jsonl (kept rows), OUT/removed_ids.txt, OUT/quality_summary.json.
"""
import hashlib
import numpy as np

from dgen.schema import fold_of, read_rows

K, TH = 5, 0.2


# ---------------- reference model (xgboost if installed, else sklearn) ----------------
def _booster(seed, n_estimators=100):
    try:
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=8)
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(n_estimators=n_estimators, max_depth=3, random_state=seed)


def _staged_gold(model, X, y, nest=100):
    if hasattr(model, "get_booster"):
        P = np.stack([model.predict_proba(X, iteration_range=(0, i))[:, 1] for i in range(1, nest)], 1)
    else:
        P = np.stack([p[:, 1] for p in model.staged_predict_proba(X)][: nest - 1], 1)
    return np.where(y[:, None] == 1, P, 1 - P)


def cllm_groups(conf, al, th=TH):
    g = np.full(len(conf), "ambiguous", dtype=object)
    g[(conf >= 1 - th) & (al <= th)] = "easy"
    g[(conf <= th) & (al <= th)] = "hard"
    return g


class Reference:
    def __init__(self, X, y, ids, k=K):
        self.k, self.fold = k, np.array([fold_of(i, k) for i in ids])
        self.models = []
        for f in range(k):
            m = _booster(f)
            m.fit(X[self.fold != f], y[self.fold != f])
            self.models.append(m)

    def score(self, X, y, folds):
        conf, al = np.zeros(len(y)), np.zeros(len(y))
        for f in range(self.k):
            s = folds == f
            if s.any():
                g = _staged_gold(self.models[f], X[s], y[s])
                conf[s], al[s] = g.mean(1), (g * (1 - g)).mean(1)
        return conf, al


def _hash(v):
    return hashlib.md5(np.round(np.asarray(v, float), 8).tobytes()).hexdigest()


def discriminability_auc(Zr, Zs, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score
    n = min(len(Zr), len(Zs), 5000)
    if n < 20:
        return None
    rng = np.random.default_rng(seed)
    X = np.vstack([Zr[rng.choice(len(Zr), n, replace=False)], Zs[rng.choice(len(Zs), n, replace=False)]])
    y = np.r_[np.zeros(n), np.ones(n)]
    return float(cross_val_score(HistGradientBoostingClassifier(random_state=seed), X, y, cv=5, scoring="roc_auc").mean())


def run_checks(spec, syn, prov, real, eval_rows=(), checks=("rules", "dedup", "distance", "discriminability", "cllm"),
               filt=("rules", "dedup", "cllm"), ref=None, cllm_th=TH):
    bad = [c for c in filt if c not in checks]
    if bad:
        raise ValueError(f"filter {bad} not among checks {list(checks)}")
    n = len(syn)
    ys = np.array([spec.y(r) for r in syn])
    flags = [{"id": spec.id(r), "y": int(ys[i]), "seed_id": prov.get(spec.id(r), {}).get("seed_id")} for i, r in enumerate(syn)]
    remove = np.zeros(n, bool)
    summ = {"n": n, "by_label": {str(l): int((ys == l).sum()) for l in (0, 1)}, "checks": list(checks), "filter": list(filt)}
    Xs = spec.matrix(syn) if n else np.zeros((0, len(spec._names)))
    Zs = spec.z(Xs) if n else Xs

    if "rules" in checks:
        v = [spec.check(spec.feats(r)) for r in syn]
        for f, x in zip(flags, v):
            f["rules"] = x
        m = np.array([bool(x) for x in v])
        summ["rules_violating"] = int(m.sum())
        if "rules" in filt:
            remove |= m
    if "dedup" in checks:
        hs = [_hash(x) for x in Xs]
        real_h = {_hash(x) for x in spec.matrix(real)}
        eval_h = {_hash(x) for x in spec.matrix(list(eval_rows))} if eval_rows else set()
        seen, dup_int = set(), np.zeros(n, bool)
        for i, h in enumerate(hs):
            dup_int[i] = h in seen
            seen.add(h)
        leak = np.array([h in eval_h for h in hs])
        same_real = np.array([h in real_h for h in hs])
        for i, f in enumerate(flags):
            f.update(dup_internal=bool(dup_int[i]), leak_eval=bool(leak[i]), copy_of_real=bool(same_real[i]))
        summ.update(dup_internal=int(dup_int.sum()), leak_eval=int(leak.sum()), copy_of_real=int(same_real.sum()))
        synth_copy = same_real & ~np.array([bool(prov.get(f["id"], {}).get("real")) for f in flags])
        summ["synthetic_copy_of_real"] = int(synth_copy.sum())
        if "dedup" in filt:      # a synthetic row identical to a real one adds nothing new; real ("hard") rows stay
            remove |= dup_int | leak | synth_copy
    Zreal, yreal = spec.z(real), np.array([spec.y(r) for r in real])
    if "distance" in checks and n:
        from sklearn.neighbors import NearestNeighbors
        rng = np.random.default_rng(0)
        far = np.zeros(n, bool)
        ratio = np.zeros(n)
        summ["distance"] = {}
        for lab in (0, 1):
            R = Zreal[yreal == lab]
            S = np.where(ys == lab)[0]
            if len(R) < 3 or not len(S):
                continue
            nn = NearestNeighbors(n_neighbors=2).fit(R)
            samp = R[rng.choice(len(R), min(3000, len(R)), replace=False)]
            rr = nn.kneighbors(samp)[0][:, 1]
            typ, p99 = float(np.median(rr)) + 1e-9, float(np.quantile(rr, 0.99))
            d = nn.kneighbors(Zs[S], n_neighbors=1)[0][:, 0]
            ratio[S], far[S] = d / typ, d > p99
            summ["distance"][str(lab)] = {"median_ratio_to_real_nn": float(np.median(d / typ)), "far": int((d > p99).sum())}
        for i, f in enumerate(flags):
            f.update(nn_ratio=round(float(ratio[i]), 4), far=bool(far[i]))
        if "distance" in filt:
            remove |= far
    if "discriminability" in checks and n:
        summ["discriminability_auc"] = {}
        for lab in (0, 1):
            S = Zs[ys == lab]
            if len(S):
                summ["discriminability_auc"][str(lab)] = discriminability_auc(Zreal[yreal == lab], S)
    if "cllm" in checks and n:
        if ref is None:
            ref = Reference(Zreal, yreal, [spec.id(r) for r in real])
        folds = np.array([fold_of(f["seed_id"] if f["seed_id"] else f["id"]) for f in flags])
        conf, al = ref.score(Zs, ys, folds)
        g = cllm_groups(conf, al, cllm_th)
        for i, f in enumerate(flags):
            f.update(cllm_conf=round(float(conf[i]), 4), cllm_al=round(float(al[i]), 4), cllm_group=str(g[i]))
        summ["cllm"] = {str(l): {k: float(np.mean(g[ys == l] == k)) if (ys == l).any() else None
                                 for k in ["easy", "ambiguous", "hard"]} for l in (0, 1)}
        if "cllm" in filt:
            remove |= g == "hard"
    if "cleanlab" in checks and n:
        try:
            from cleanlab.filter import find_label_issues
            from sklearn.model_selection import cross_val_predict
            X = np.vstack([Zreal, Zs])
            y = np.r_[yreal, ys]
            pr = cross_val_predict(_booster(0), X, y, cv=K, method="predict_proba")
            iss = find_label_issues(y, pr)[len(real):]
            for i, f in enumerate(flags):
                f["cleanlab_issue"] = bool(iss[i])
            summ["cleanlab_issues"] = int(iss.sum())
            if "cleanlab" in filt:
                remove |= iss
        except ImportError:
            summ["cleanlab_issues"] = "cleanlab not installed (skipped)"
    for i, f in enumerate(flags):
        f["removed"] = bool(remove[i])
    kept = [r for r, rm in zip(syn, remove) if not rm]
    summ["kept"] = len(kept)
    summ["kept_by_label"] = {str(l): int(((ys == l) & ~remove).sum()) for l in (0, 1)}
    by_type = {}
    for f, r in zip(flags, syn):
        t = str(prov.get(spec.id(r), {}).get("type"))
        d = by_type.setdefault(t, {"n": 0, "kept": 0})
        d["n"] += 1
        d["kept"] += int(not f["removed"])
    summ["by_type"] = by_type
    return kept, flags, summ, ref


def learnability(spec, real, fails, W=None, ref=None, th=TH):
    Zr, yr = spec.z(real), np.array([spec.y(r) for r in real])
    if ref is None:
        ref = Reference(Zr, yr, [spec.id(r) for r in real])
    ids = [spec.id(r) for r in fails]
    y = np.array([spec.y(r) for r in fails])
    conf, al = ref.score(spec.z(fails), y, np.array([fold_of(i) for i in ids]))
    g = cllm_groups(conf, al, th)
    kinds = np.array([r["_diag"]["kind"] for r in fails])
    share = lambda m: {"n": int(m.sum()), **{k: (float(np.mean(g[m] == k)) if m.any() else None) for k in ["easy", "ambiguous", "hard"]}}  # noqa: E731
    out = {"by_kind": {k: share(kinds == k) for k in ["FN", "FP"]}}
    if W is not None:
        of = {i: t["key"] for t in W["types"] for i in t["member_ids"]}
        tt = np.array([of.get(i, "other") for i in ids])
        out["by_type"] = {k: share(tt == k) for k in sorted(set(tt))}
    return out, ref


def _load_many(spec, s):
    rows = []
    for p in [x for x in s.split(",") if x]:
        rows += read_rows(p, spec.fmt if not p.endswith(".jsonl") else "jsonl")
    return rows
