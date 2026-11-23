"""Step 3 - generate rows aimed at the failures (pick one method per run; one run = one "arm").

Methods (all keep the label of their seed; seeds are always REAL rows, never generated ones):
  hard        Hard-example mining: add the real failure rows themselves (no synthesis). Without replacement; if
              fewer than n exist, all are used (stats say so). The reference point for every synthetic method.
  noise       Perturbation: seed failure + Gaussian noise (sd = params.sigma, in standardised units) on a random
              params.frac of the features, then repaired to satisfy the constraints.
  interp      Targeted interpolation: seed failure -> one of its k nearest SAME-LABEL rows (failures + training
              rows), new = seed + lam * (neighbour - seed), lam ~ U(0, params.lam_max). Stays near the failure.
  smote       SMOTE (Chawla et al. 2002) on the training rows of params.label (not targeted; a common baseline).
  borderline  Borderline-SMOTE-1 (Han et al. 2005): SMOTE from "danger" rows of params.label only (m = 10 neighbours,
              half or more but not all of the other label).
  external    Rows produced elsewhere (e.g. an LLM generator) in params.external (a jsonl file); they are only repaired / checked
              here and given provenance (seed_id taken from the row's "_seed_id" field if present).
Budget across weakness types (targeted methods; see reference/recipe_space.md): target.alloc: size (proportional to type size, default) or uniform.
Every row: spec.repair -> spec.check; rows that still violate a rule are dropped and resampled (counted).
Writes OUT/synthetic.jsonl (training-row format), OUT/provenance.jsonl (id, method, seed_id, partner_id, type, ...),
OUT/stats.json. Refuses to overwrite.
"""
import numpy as np


TARGETED = {"hard", "noise", "interp"}


def allocate(n, sizes, how="size"):
    keys = list(sizes)
    w = np.array([sizes[k] for k in keys], float) if how == "size" else np.ones(len(keys))
    w = w / w.sum()
    raw = w * n
    q = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - q))[: n - q.sum()]:
        q[i] += 1
    return dict(zip(keys, q.tolist()))


def _seed_pool(spec, fails, kinds, types, W):
    """failure rows grouped by weakness type (or by kind when no weakness file)."""
    of_id = {}
    if W is not None:
        for t in W["types"]:
            for i in t["member_ids"]:
                of_id[i] = t["key"]
    pools = {}
    for r in fails:
        if r["_diag"]["kind"] not in kinds:
            continue
        key = of_id.get(spec.id(r), r["_diag"]["kind"]) if W is not None else r["_diag"]["kind"]
        if types and key not in types:
            continue
        pools.setdefault(key, []).append(r)
    return pools


def generate(spec, method, n, fails=(), train=(), W=None, kinds=("FN", "FP"), types=None, alloc="size", label=1,
             sigma=0.1, frac=0.3, lam_max=0.5, k=5, external=None, seed=0, prefix="syn"):
    rng = np.random.default_rng(seed)
    spec.names((list(fails) or list(train) or list(external))[0])
    out, prov, drops = [], [], {}
    stats = {"method": method, "requested": n}

    def emit(seed_row, f, y, info):
        f = spec.repair(f)
        bad = spec.check(f)
        if bad:
            for b in bad:
                drops[b] = drops.get(b, 0) + 1
            return False
        nid = f"{prefix}_{method}_{len(out):06d}"
        out.append(spec.make_row(seed_row, f, y, nid))
        prov.append({"id": nid, "method": method, "seed_id": spec.id(seed_row), **info})
        return True

    if method == "external":
        for i, r in enumerate(external):
            sid = r.get("_seed_id")
            f = spec.feats(r)
            info = {"seed_id_external": sid, "type": r.get("_type")}
            if emit(r, f, spec.y(r), info):
                if sid:
                    prov[-1]["seed_id"] = sid
        stats.update(n=len(out), dropped_by_rule=drops)
        return out, prov, stats

    if method in TARGETED:
        pools = _seed_pool(spec, fails, kinds, types, W)
        if not pools:
            raise SystemExit("no failure rows match --kinds / --types")
        quota = allocate(n, {k_: len(v) for k_, v in pools.items()}, alloc)
        stats["quota"] = quota
        same = {}
        if method == "interp":
            from sklearn.neighbors import NearestNeighbors
            for lab in (0, 1):
                ref = [r for r in list(train) + list(fails) if spec.y(r) == lab]
                if ref:
                    same[lab] = (ref, NearestNeighbors(n_neighbors=min(k + 1, len(ref))).fit(spec.z(ref)))
        for key, rows in pools.items():
            want = quota[key]
            if method == "hard":
                take = rng.choice(len(rows), min(want, len(rows)), replace=False)
                for i in take:
                    r = rows[i]
                    emit(r, spec.feats(r), spec.y(r), {"type": key, "real": True})
                if want > len(rows):
                    stats.setdefault("short", {})[key] = want - len(rows)
                continue
            Z = spec.z(rows)
            got, tries = 0, 0
            while got < want:
                tries += 1
                if tries > 50 * want + 100:
                    stats.setdefault("short", {})[key] = want - got
                    break
                i = int(rng.integers(len(rows)))
                r, y = rows[i], spec.y(rows[i])
                z = Z[i].copy()
                info = {"type": key}
                if method == "noise":
                    m = rng.random(len(z)) < frac
                    if not m.any():
                        m[rng.integers(len(z))] = True
                    z[m] += rng.normal(0, sigma, m.sum())
                    info.update(sigma=sigma, n_perturbed=int(m.sum()))
                else:
                    ref, nn = same[y]
                    nb = nn.kneighbors(Z[i:i + 1], return_distance=False)[0]
                    nb = [j for j in nb if spec.id(ref[j]) != spec.id(r)][:k]
                    j = int(rng.choice(nb))
                    lam = float(rng.uniform(0, lam_max))
                    z = z + lam * (spec.z([ref[j]])[0] - z)
                    info.update(partner_id=spec.id(ref[j]), lam=lam)
                got += emit(r, spec.from_z(z), y, info)
        stats.update(n=len(out), dropped_by_rule=drops)
        return out, prov, stats

    # untargeted SMOTE family on training rows of `label`
    from sklearn.neighbors import NearestNeighbors
    y = np.array([spec.y(r) for r in train])
    Z = spec.z(list(train))
    pos = np.where(y == label)[0]
    nb = NearestNeighbors(n_neighbors=k + 1).fit(Z[pos]).kneighbors(Z[pos], return_distance=False)[:, 1:]
    w = np.ones(len(pos))
    if method == "borderline":
        m_ = 10
        nb_all = NearestNeighbors(n_neighbors=m_ + 1).fit(Z).kneighbors(Z[pos], return_distance=False)[:, 1:]
        n_other = (y[nb_all] != label).sum(1)
        danger = (n_other >= m_ / 2) & (n_other < m_)
        stats.update(n_danger=int(danger.sum()))
        w = danger.astype(float) if danger.sum() >= 10 else n_other / m_ + 1e-9
    w = w / w.sum()
    tries = 0
    while len(out) < n:
        tries += 1
        if tries > 50 * n:
            stats["short"] = n - len(out)
            break
        a_ = int(rng.choice(len(pos), p=w))
        b_ = int(nb[a_, rng.integers(k)])
        lam = float(rng.random())
        z = Z[pos[a_]] + lam * (Z[pos[b_]] - Z[pos[a_]])
        emit(train[pos[a_]], spec.from_z(z), label, {"partner_id": spec.id(train[pos[b_]]), "lam": lam, "type": None})
    stats.update(n=len(out), dropped_by_rule=drops)
    return out, prov, stats
