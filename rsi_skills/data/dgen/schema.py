"""Dataset schema: how rows are read, which fields are id / label / features / group, and which constraints every
valid row obeys. Everything task-specific lives in one schema file (configs/schemas/*.yaml); the rest of dgen
only talks to DataSpec. Keys are documented in reference/schema.md.
"""
import copy
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


def load_mapping(path) -> dict:
    """YAML (.yaml/.yml, needs pyyaml) or JSON file -> dict."""
    p = Path(path)
    text = p.read_text()
    if p.suffix in (".yaml", ".yml"):
        import yaml
        return yaml.safe_load(text) or {}
    return json.loads(text)


# ---------------- dotted paths ----------------
def get(row, path):
    for p in path.split("."):
        row = row[p]
    return row


def put(row, path, value):
    ps = path.split(".")
    for p in ps[:-1]:
        row = row.setdefault(p, {})
    row[ps[-1]] = value


def read_rows(path, fmt=None):
    path = str(path)
    fmt = fmt or ("csv" if path.endswith(".csv") else "jsonl")
    if fmt == "csv":
        with open(path, newline="") as f:
            return [dict(r) for r in csv.DictReader(f)]
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_rows(path, rows, fmt=None):
    path = str(path)
    fmt = fmt or ("csv" if path.endswith(".csv") else "jsonl")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if fmt == "csv":
        keys = list(dict.fromkeys(k for r in rows for k in r if k != "_diag"))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    else:
        with open(path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)


def refuse_overwrite(*paths):
    for p in paths:
        if Path(p).exists():
            raise SystemExit(f"{p} exists, not overwriting (use a new --out)")


def fold_of(s, k=5):
    return int(hashlib.md5(str(s).encode()).hexdigest(), 16) % k


# ---------------- spec ----------------
class DataSpec:
    def __init__(self, config, real_rows=None):
        self.path = Path(config).resolve() if isinstance(config, (str, Path)) else None
        self.cfg = load_mapping(config) if self.path else dict(config)
        c = self.cfg
        self.fmt = c.get("format", "jsonl")
        self.id_path, self.label_path = c.get("id", "id"), c["label"]
        self.group_path = c.get("group")
        fs = c["features"]
        self.feat_path = fs.get("path")
        self._names = fs.get("columns")
        self.cons = c.get("constraints", {})
        self.transform = c.get("transform", "auto")
        self.adapter = None
        if c.get("adapter"):
            ap = Path(c["adapter"]).expanduser()
            if not ap.is_absolute() and self.path is not None:
                ap = self.path.parent / ap
            spec = importlib.util.spec_from_file_location("dg_adapter", ap)
            self.adapter = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.adapter)
        self.fitted = False
        if real_rows is not None:
            self.fit(real_rows)

    # --- field access ---
    def names(self, row=None):
        if self._names is None:
            self._names = list(get(row, self.feat_path).keys())
        return self._names

    def id(self, r):
        return str(get(r, self.id_path))

    def y(self, r):
        return int(float(get(r, self.label_path)))

    def group(self, r):
        return get(r, self.group_path) if self.group_path else None

    def feats(self, r):
        n = self.names(r)
        src = get(r, self.feat_path) if self.feat_path else r
        return {k: float(src[k]) for k in n}

    def matrix(self, rows):
        n = self.names(rows[0])
        src = (lambda r: get(r, self.feat_path)) if self.feat_path else (lambda r: r)
        return np.array([[float(src(r)[k]) for k in n] for r in rows], dtype=float)

    # --- fitted on real rows: transform scaler, auto constraints, observed ranges ---
    def fit(self, rows):
        X = self.matrix(rows)
        n = self.names(rows[0])
        nonneg_all = (X >= 0).all(0)
        if self.transform == "log1p":
            self.logm = np.ones(len(n), bool)
        elif self.transform == "none":
            self.logm = np.zeros(len(n), bool)
        else:
            self.logm = nonneg_all
        T = self._t(X)
        self.mu, self.sd = T.mean(0), T.std(0) + 1e-9
        ints = self.cons.get("integer", [])
        self.int_fields = [k for k, j in zip(n, range(len(n))) if np.all(X[:, j] == np.round(X[:, j]))] \
            if ints == "auto" else list(ints)
        nn = self.cons.get("nonneg", [])
        self.nonneg = [k for k, ok in zip(n, nonneg_all) if ok] if nn == "auto" else list(nn)
        self.lo, self.hi = dict(zip(n, X.min(0))), dict(zip(n, X.max(0)))
        self.fitted = True
        return self

    def _t(self, X):
        T = X.copy()
        T[:, self.logm] = np.log1p(np.maximum(T[:, self.logm], 0))
        return T

    def z(self, rows_or_X):
        X = rows_or_X if isinstance(rows_or_X, np.ndarray) else self.matrix(rows_or_X)
        return (self._t(X) - self.mu) / self.sd

    def from_z(self, z):
        t = z * self.sd + self.mu
        t[self.logm] = np.expm1(t[self.logm])
        return dict(zip(self._names, map(float, t)))

    # --- constraints ---
    def repair(self, f):
        f = dict(f)
        for k in self.nonneg:
            f[k] = max(0.0, f[k])
        for k, (lo, hi) in self.cons.get("bounds", {}).items():
            f[k] = min(max(f[k], lo), hi)
        if self.cons.get("clip_to_observed", True) and self.fitted:
            for k in f:
                f[k] = min(max(f[k], self.lo[k]), self.hi[k])
        for k in self.int_fields:
            f[k] = float(round(f[k]))
        for _ in range(2):      # relations can interact; two passes settle the ones expressible here
            for rel in self.cons.get("relations", []):
                if "order" in rel:
                    ks = rel["order"]
                    lo, hi = sorted([f[ks[0]], f[ks[-1]]])
                    f[ks[0]], f[ks[-1]] = lo, hi
                    for k in ks[1:-1]:
                        f[k] = min(max(f[k], lo), hi)
                elif "zero_if_zero" in rel:
                    if f[rel["zero_if_zero"]] == 0:
                        for k in rel["then"]:
                            f[k] = 0.0
                elif "sum" in rel:
                    f[rel["sum"]] = sum(f[k] for k in rel["of"])
                elif "diff" in rel:
                    f[rel["diff"]] = f[rel["a"]] - f[rel["b"]]
        if self.adapter is not None and hasattr(self.adapter, "repair"):
            f = self.adapter.repair(f)
        return {k: float(v) for k, v in f.items()}

    def rules(self):
        """(name, fn(features) -> bool) for every generic constraint."""
        R = [("finite", lambda f: all(math.isfinite(v) for v in f.values()))]
        R += [(f"nonneg:{k}", (lambda k: lambda f: f[k] >= 0)(k)) for k in self.nonneg]
        R += [(f"integer:{k}", (lambda k: lambda f: float(f[k]).is_integer())(k)) for k in self.int_fields]
        for k, (lo, hi) in self.cons.get("bounds", {}).items():
            R.append((f"bounds:{k}", (lambda k, lo, hi: lambda f: lo <= f[k] <= hi)(k, lo, hi)))
        for rel in self.cons.get("relations", []):
            if "order" in rel:
                ks = rel["order"]
                R.append(("order:" + "<=".join(ks), (lambda ks: lambda f: all(f[a] <= f[b] + 1e-9 for a, b in zip(ks, ks[1:])))(ks)))
            elif "zero_if_zero" in rel:
                R.append((f"zero_if_zero:{rel['zero_if_zero']}",
                          (lambda r: lambda f: f[r["zero_if_zero"]] != 0 or all(f[k] == 0 for k in r["then"]))(rel)))
            elif "sum" in rel:
                R.append((f"sum:{rel['sum']}", (lambda r: lambda f: abs(f[r["sum"]] - sum(f[k] for k in r["of"])) <= 1e-6 * max(1, abs(f[r["sum"]])))(rel)))
            elif "diff" in rel:
                R.append((f"diff:{rel['diff']}", (lambda r: lambda f: abs(f[r["diff"]] - (f[r["a"]] - f[r["b"]])) <= 1e-6 * max(1, abs(f[r["diff"]])))(rel)))
        return R

    def check(self, f):
        """Violated rule names ([] = valid)."""
        if not self.fitted:
            raise RuntimeError("DataSpec.fit(real_rows) first (auto constraints are learned from real rows)")
        if set(f) != set(self._names):
            return ["schema: feature names differ"]
        bad = []
        for n, fn in self.rules():
            try:
                ok = fn(f)
            except Exception:   # noqa: BLE001 - malformed record = failure
                ok = False
            if not ok:
                bad.append(n)
        if self.adapter is not None and hasattr(self.adapter, "check"):
            bad += self.adapter.check(f)
        return bad

    # --- building rows ---
    def make_row(self, seed_row, features, y, new_id):
        r = copy.deepcopy(seed_row)
        put(r, self.id_path, new_id)
        if self.feat_path:
            put(r, self.feat_path, {k: _num(features[k], k in self.int_fields) for k in self._names})
        else:
            for k in self._names:
                r[k] = _num(features[k], k in self.int_fields)
        put(r, self.label_path, int(y))
        for k, v in self.cfg.get("label_fields", {}).get(str(int(y)), {}).items():
            put(r, k, copy.deepcopy(v))
        for k, v in self.cfg.get("new_row", {}).items():
            put(r, k, new_id if v == "$id" else v)
        r.pop("_diag", None)
        return r


def _num(v, is_int):
    return int(round(v)) if is_int else float(round(v, 10))


# ---------------- proposals ----------------
def infer(spec, rows):
    """Proposals only (review them before putting them into the config)."""
    X = spec.matrix(rows)
    n = spec.names(rows[0])
    out = {"integer": [k for j, k in enumerate(n) if np.all(X[:, j] == np.round(X[:, j]))],
           "nonneg": [k for j, k in enumerate(n) if (X[:, j] >= 0).all()],
           "observed_range": {k: [float(X[:, j].min()), float(X[:, j].max())] for j, k in enumerate(n)}}
    # pairwise a <= b that holds on every row and is not implied by a constant / disjoint ranges
    order = []
    for i in range(len(n)):
        for j in range(len(n)):
            if i != j and np.all(X[:, i] <= X[:, j]) and np.any(X[:, i] < X[:, j]) and np.any(X[:, i] == X[:, j]) \
                    and X[:, i].max() > X[:, j].min():
                order.append([n[i], n[j]])
    out["order_candidates (a <= b on 100% of rows, ties occur)"] = order
    return out


def rule_pass_rates(spec, rows) -> dict:
    """Pass rate of every rule on real rows (all must be 1.0) and the rows the adapter rejects."""
    F = [spec.feats(r) for r in rows]
    res = {n: float(np.mean([bool(fn(f)) for f in F])) for n, fn in spec.rules()}
    bad = sum(bool(spec.adapter.check(f)) for f in F) if spec.adapter and hasattr(spec.adapter, "check") else 0
    return {"rows": len(F), "n_rules": len(res), "below_100": {k: v for k, v in res.items() if v < 1},
            "adapter_violating_rows": int(bad)}
