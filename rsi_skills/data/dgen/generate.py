"""Step 3 - generate rows aimed at the failures (one method per recipe; one recipe = one "arm").

Only the methods run in Stage 1 (Elliptic++ x Elephant-1); all keep the label of their seed, and seeds are always
REAL rows, never generated ones:
  hard        C2. Hard-example mining: add the real failure rows themselves (no synthesis). Without replacement; if
              fewer than n exist, all are used (stats say so). The reference point for every synthetic method.
  smote       C1. SMOTE (Chawla et al. 2002) on the training rows of params.label (not targeted; a common baseline).
  borderline  M1. Borderline-SMOTE-1 (Han et al. 2005): SMOTE from "danger" rows of params.label only (m = 10
              neighbours, half or more but not all of the other label).
  external    M2 / M3. Rows produced elsewhere, e.g. by the LLM generator (reference/external_llm.md), in
              params.external (jsonl). Here they are only repaired, checked and given provenance: seed_id from the
              row's "_seed_id" or from params.provenance (a jsonl with id, seed_id[, type]); the weakness type from
              "_type", the provenance file, or the type the seed belongs to in weakness.json.
Budget across weakness types (hard; see reference/recipe_space.md): target.alloc: size (proportional to type size,
default) or uniform.
Every row: spec.repair -> spec.check; rows that still violate a rule are dropped (and, for smote/borderline, resampled).
Writes OUT/synthetic.jsonl (training-row format), OUT/provenance.jsonl (id, method, seed_id, partner_id, type, ...),
OUT/stats.json. Refuses to overwrite.
"""
import numpy as np


TARGETED = {"hard"}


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
             k=5, external=None, provenance=None, skip_types=(), seed=0, prefix="syn"):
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
        ext_prov = {str(p["id"]): p for p in (provenance or [])}
        type_of = {i: t["key"] for t in (W or {}).get("types", []) for i in t["member_ids"]}
        seed_rows = {spec.id(r): r for r in fails}
        skipped, no_seed = {}, 0
        for r in external:
            ep = ext_prov.get(str(spec.id(r)), {})
            sid = r.get("_seed_id", ep.get("seed_id"))
            typ = r.get("_type", ep.get("type")) or type_of.get(sid)
            if typ in skip_types:
                skipped[typ] = skipped.get(typ, 0) + 1
                continue
            info = {"type": typ, "external_id": spec.id(r),
                    **{k_: ep[k_] for k_ in ("judge", "cluster", "arm") if k_ in ep}}
            if sid is None:
                no_seed += 1
            elif sid not in seed_rows:
                info["seed_not_in_failures"] = True
            if emit(r, spec.feats(r), spec.y(r), info) and sid is not None:
                prov[-1]["seed_id"] = sid
        stats.update(n=len(out), read=len(external), dropped_by_rule=drops, skipped_by_type=skipped,
                     without_seed_id=no_seed)
        return out, prov, stats

    if method in TARGETED:
        pools = _seed_pool(spec, fails, kinds, types, W)
        if not pools:
            raise SystemExit("no failure rows match --kinds / --types")
        quota = allocate(n, {k_: len(v) for k_, v in pools.items()}, alloc)
        stats["quota"] = quota
        for key, rows in pools.items():
            want = quota[key]
            take = rng.choice(len(rows), min(want, len(rows)), replace=False)
            for i in take:
                r = rows[i]
                emit(r, spec.feats(r), spec.y(r), {"type": key, "real": True})
            if want > len(rows):
                stats.setdefault("short", {})[key] = want - len(rows)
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
