"""Step 2 - group failures into weakness types and describe each one (no LLM needed).

  python weakness.py --config C.json --failures DIAG/failures.jsonl --ok DIAG/ok_sample.jsonl --out DIAG/weakness.json
  python weakness.py --assign --weakness DIAG/weakness.json --config C.json --rows test.jsonl --out regions.csv

FN and FP are clustered separately: KMeans on standardised (log1p for non-negative features) features, k in 1..kmax
chosen by silhouette (k = 1 when there are too few failures or no k reaches --min_sil). Each type gets:
  size, share of all failures of its kind, centroid, p90 radius (in standardised units),
  "signature": the features whose median differs most from CORRECTLY predicted rows of the same label
               (difference in standard deviations, plus both medians in original units).
The scaler is stored, so the file can be used on its own later (assign rows to types, per-type metrics).
--assign: each row -> nearest type whose p90 radius contains it, else "other" (types are disjoint).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from schema import DataSpec, read_rows, refuse_overwrite

OTHER = "other"


def choose_k(Z, kmax, seed, min_sil=0.1, sample=3000):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    if len(Z) < 20:
        return 1, None, np.zeros(len(Z), int)
    rng = np.random.default_rng(seed)
    best = (1, None, np.zeros(len(Z), int))
    for k in range(2, min(kmax, len(Z) // 10) + 1):
        lab = KMeans(k, n_init=10, random_state=seed).fit_predict(Z)
        ix = rng.choice(len(Z), min(sample, len(Z)), replace=False)
        if len(set(lab[ix])) < 2:
            continue
        s = float(silhouette_score(Z[ix], lab[ix]))
        if s >= min_sil and (best[1] is None or s > best[1]):
            best = (k, s, lab)
    return best


def build(spec, fails, ok, kmax=6, seed=0, top=5, min_sil=0.1):
    names = spec.names(fails[0] if fails else ok[0])
    out = {"names": names, "scaler": {"mu": spec.mu.tolist(), "sd": spec.sd.tolist(), "log1p": spec.logm.tolist()},
           "types": []}
    for kind, lab in [("FN", 1), ("FP", 0)]:
        F = [r for r in fails if r["_diag"]["kind"] == kind]
        R = [r for r in ok if spec.y(r) == lab]
        if not F:
            continue
        Z = spec.z(F)
        k, sil, labels = choose_k(Z, kmax, seed, min_sil)
        Zr = spec.z(R) if R else None
        Xf, Xr = spec.matrix(F), (spec.matrix(R) if R else None)
        for g in range(k):
            m = labels == g
            cent = Z[m].mean(0)
            rad = float(np.quantile(np.linalg.norm(Z[m] - cent, axis=1), 0.9))
            sig = []
            if Zr is not None:
                d = np.median(Z[m], 0) - np.median(Zr, 0)
                for j in np.argsort(-np.abs(d))[:top]:
                    sig.append({"feature": names[j], "diff_sd": round(float(d[j]), 3),
                                "median_type": float(np.median(Xf[m, j])), "median_correct": float(np.median(Xr[:, j]))})
            out["types"].append({
                "key": f"{kind}{g}", "kind": kind, "label": lab, "size": int(m.sum()),
                "share_of_kind": round(float(m.mean()), 4), "silhouette_of_k": sil, "k": k,
                "centroid": cent.tolist(), "radius_p90": rad, "signature": sig,
                "member_ids": [spec.id(F[i]) for i in np.where(m)[0]],
                "mean_p": float(np.mean([F[i]["_diag"]["p"] for i in np.where(m)[0]]))})
    return out


class Types:
    """Load weakness.json; assign rows to disjoint regions; map failure ids to their type."""

    def __init__(self, W):
        W = json.loads(Path(W).read_text()) if isinstance(W, (str, Path)) else W
        self.W = W
        self.names = W["names"]
        self.mu, self.sd = np.array(W["scaler"]["mu"]), np.array(W["scaler"]["sd"])
        self.logm = np.array(W["scaler"]["log1p"], bool)
        self.keys = [t["key"] for t in W["types"]]
        self.cent = np.array([t["centroid"] for t in W["types"]]) if W["types"] else np.zeros((0, len(self.names)))
        self.rad = np.array([t["radius_p90"] for t in W["types"]])
        self.kind = {t["key"]: t["kind"] for t in W["types"]}
        self.of_id = {i: t["key"] for t in W["types"] for i in t["member_ids"]}

    def z(self, X):
        T = X.copy()
        T[:, self.logm] = np.log1p(np.maximum(T[:, self.logm], 0))
        return (T - self.mu) / self.sd

    def region(self, X, kind=None):
        if not len(self.keys):
            return np.array([OTHER] * len(X), dtype=object)
        D = np.linalg.norm(self.z(X)[:, None, :] - self.cent[None], axis=2)
        ok = D <= self.rad[None]
        if kind is not None:
            ok &= np.array([self.kind[k] == kind for k in self.keys])[None]
        Din = np.where(ok, D, np.inf)
        j = Din.argmin(1)
        hit = np.isfinite(Din[np.arange(len(X)), j])
        return np.array([self.keys[x] if h else OTHER for x, h in zip(j, hit)], dtype=object)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--failures", default="")
    ap.add_argument("--ok", default="")
    ap.add_argument("--kmax", type=int, default=6)
    ap.add_argument("--min_sil", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--assign", action="store_true")
    ap.add_argument("--weakness", default="")
    ap.add_argument("--rows", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    refuse_overwrite(a.out)
    spec = DataSpec(a.config)
    if a.assign:
        T = Types(a.weakness)
        rows = read_rows(a.rows, spec.fmt)
        spec._names = T.names
        reg = T.region(spec.matrix(rows))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            f.write("id,region\n")
            f.writelines(f"{spec.id(r)},{g}\n" for r, g in zip(rows, reg))
        v, c = np.unique(reg, return_counts=True)
        print(json.dumps(dict(zip(v.tolist(), c.tolist()))))
        return
    fails, ok = read_rows(a.failures, "jsonl"), read_rows(a.ok, "jsonl")
    spec.fit(fails + ok)
    W = build(spec, fails, ok, a.kmax, a.seed, min_sil=a.min_sil)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(W, indent=1))
    for t in W["types"]:
        s = "; ".join(f"{x['feature']} {x['median_type']:.4g} vs {x['median_correct']:.4g}" for x in t["signature"][:3])
        print(f"{t['key']}: n={t['size']} ({t['share_of_kind']:.0%} of {t['kind']}) | {s}")


if __name__ == "__main__":
    main()
