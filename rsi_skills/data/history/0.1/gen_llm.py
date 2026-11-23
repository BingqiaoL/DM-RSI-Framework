"""M2 (LLM2LLM-style) and M3 (PaDA-Agent-style) generation from REAL failure rows of the diagnosis pool.

Shared mechanics (so M2 vs M3 differ only in the guidance):
  - every generated record starts from a real failure seed (never from a synthetic record: LLM2LLM ablation);
  - Claude (claude-sonnet-5-5) returns 5 variants per call as feature DELTAS from the seed, merged and repaired
    (featurize.repair), then rule QC (qc.check) and the OpenAI judge (judge.py, score >= 7 kept);
  - rejected candidates' judge reasons are fed back in up to 2 more rounds (PaDA: regenerate with feedback, <= 3 tries);
  - labels are kept: FN seeds (illicit misread as licit) -> illicit variants; FP seeds -> licit variants.
M2: guidance = "the detector misclassified THIS record" (per-item).
M3: failures clustered (KMeans on standardised log features, k by silhouette, FN and FP separately); per cluster Claude
    analyses 12 member records against correctly classified rows -> error pattern + generation strategy (PaDA's
    pattern / strategy agents); guidance = that pattern + strategy. Clustering is on features rather than on embeddings of
    the analysis text (PaDA) because the inputs are tabular and the clusters must also be applied to test rows later.
"""
import json
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import judge as J
import llm
import qc
from featurize import make_row, repair

SYSTEM = ("You generate synthetic training records for a Bitcoin illicit-address detector. Each record holds the 55 "
          "lifetime statistics of an address in the Elliptic++ dataset. Your records must stay realistic and internally "
          "consistent (counts are integers, min <= median/mean <= max <= total, block numbers stay in the dataset range "
          "of about 391000-488000, lifetime = last block - first block, an address that never sends has zero sent "
          "amounts). Do not copy the seed; make each variant a different but plausible address of the same class.")

M2_PROMPT = """A detector misclassified this real address record.
True label: {label}. Detector P(illicit) = {p:.3f} (decision threshold {thr:.3f}), so it was a {kind}.

Seed record:
{seed}

Write {n} new {label} records that a detector could misclassify in the same way, varying the details (amounts,
counts, timing) so they are not near-copies. Return ONLY a JSON list of {n} objects; each object maps feature names
to NEW values for the features you change (change 3-10 features; unchanged features keep the seed value; total_txs and lifetime_in_blocks are recomputed for you; keep each group consistent: min <= median, mean <= max <= total, and for a single-transaction address min = max = mean = median = total).
Write the JSON compactly on one line (no indentation) and output nothing else.{feedback}"""

M3_PROMPT = """Error pattern found in the detector's mistakes ({kind}: true label {label}):
{pattern}
Generation strategy:
{strategy}

Seed record (a real member of this error cluster):
{seed}

Following the strategy, write {n} new {label} records that exhibit this error pattern. Return ONLY a JSON list of {n}
objects; each object maps feature names
to NEW values for the features you change (change 3-10 features; unchanged features keep the seed value; total_txs and lifetime_in_blocks are recomputed for you; keep each group consistent: min <= median, mean <= max <= total, and for a single-transaction address min = max = mean = median = total).
Write the JSON compactly on one line (no indentation) and output nothing else.{feedback}"""

ANALYSIS_PROMPT = """You are analysing systematic errors of a Bitcoin illicit-address detector (Elliptic++ address
lifetime statistics). Below are {m} records it got WRONG ({kind}: true label {label}, detector said {wrong}), and the
median feature values of correctly classified {label} records and of {wrong} records for reference.

Misclassified records (with detector P(illicit)):
{records}

Median of correctly classified {label} records: {med_ok}
Median of {wrong} records: {med_other}

1. analysis: why does the detector misread these records? (root cause, 2-4 sentences)
2. pattern: the shared error pattern in one or two sentences, in terms of the features.
3. strategy: how to generate new {label} training records that teach the detector this pattern (which features to
   vary, in which ranges), 2-4 sentences.
Return ONLY JSON: {{"analysis": "...", "pattern": "...", "strategy": "..."}}"""


def _compact(f):
    return json.dumps(f, separators=(",", ":"))


def _variants(seed_row, deltas, names):
    out = []
    for d in deltas if isinstance(deltas, list) else []:
        if not isinstance(d, dict):
            continue
        f = dict(seed_row["state"]["features"])
        ok = True
        for k, v in d.items():
            if k not in f:
                continue
            try:
                f[k] = float(v)
            except (TypeError, ValueError):
                ok = False
        if ok:
            out.append(repair(f))
    return out


def _call(prompt, tag):
    try:
        return llm.extract_json(llm.claude(prompt, system=SYSTEM, max_tokens=8000, tag=tag))
    except Exception as e:   # noqa: BLE001 - one failed call just yields no candidates
        return {"_error": str(e)[:200]}


def generate(failures, names, n_per_label, mode, out_prefix, seed=0, per_call=5, workers=8, clusters=None,
             log=print, keep_threshold=7, kinds=("FN", "FP"), start_index=0, n_by_kind=None):
    """failures: rows with _diag {p, kind, thr}. Returns rows, provenance, stats."""
    rng = random.Random(seed)
    by_kind = {"FN": [r for r in failures if r["_diag"]["kind"] == "FN"],
               "FP": [r for r in failures if r["_diag"]["kind"] == "FP"]}
    kept_rows, prov, stats = [], [], {"mode": mode, "rounds": [], "rule_fail": 0, "judge_fail": 0, "call_errors": 0}
    seen = set()
    for kind, label, y in [("FN", "illicit", 1), ("FP", "licit", 0)]:
        if kind not in kinds:
            continue
        n_per_label = (n_by_kind or {}).get(kind, n_per_label)
        pool = by_kind[kind]
        kept = []
        feedback = {}
        for rnd in range(3):
            need = n_per_label - len(kept)
            if need <= 0:
                break
            n_calls = int(np.ceil(need * (1.3 if rnd == 0 else 1.6) / per_call))
            jobs = []
            for c in range(n_calls):
                if mode == "M2":
                    s = rng.choice(pool)
                    g = None
                else:   # M3: pick a cluster proportional to its size, then a seed inside it
                    cl = clusters[kind]
                    g = rng.choices(range(len(cl["groups"])), weights=[len(x["members"]) for x in cl["groups"]])[0]
                    s = pool[rng.choice(cl["groups"][g]["members"])]
                fb = feedback.get(s["id"] if mode == "M2" else g)
                fbtxt = f"\n\nEarlier candidates were rejected by a quality checker for: {fb}. Avoid these problems." if fb else ""
                if mode == "M2":
                    prompt = M2_PROMPT.format(label=label, p=s["_diag"]["p"], thr=s["_diag"]["thr"],
                                              kind="false negative" if kind == "FN" else "false positive",
                                              seed=_compact(s["state"]["features"]), n=per_call, feedback=fbtxt)
                else:
                    gg = clusters[kind]["groups"][g]
                    prompt = M3_PROMPT.format(kind=kind, label=label, pattern=gg["pattern"], strategy=gg["strategy"],
                                              seed=_compact(s["state"]["features"]), n=per_call, feedback=fbtxt)
                jobs.append((s, g, prompt))
            with ThreadPoolExecutor(workers) as ex:
                replies = list(ex.map(lambda j: _call(j[2], f"{mode}_{kind}_r{rnd}"), jobs))
            cands = []
            for (s, g, _), rep in zip(jobs, replies):
                if isinstance(rep, dict) and "_error" in rep:
                    stats["call_errors"] += 1
                    continue
                for f in _variants(s, rep, names):
                    h = qc.feature_hash(f)
                    if h in seen or f == s["state"]["features"]:
                        continue
                    seen.add(h)
                    if qc.check(f, names):
                        stats["rule_fail"] += 1
                        continue
                    cands.append((s, g, f))
            pattern_of = (lambda g: clusters[kind]["groups"][g]["pattern"]) if mode == "M3" else (lambda g: "")
            scores = []
            for i in range(0, len(cands), 50):
                part = cands[i:i + 50]
                pats = {pattern_of(g) for _, g, _ in part}
                scores += J.judge([f for _, _, f in part], [y] * len(part),
                                  pattern=" | ".join(sorted(pats))[:1500], tag=f"judge_{mode}_{kind}")
            n_ok = 0
            for (s, g, f), (sc, why) in zip(cands, scores):
                if sc is not None and sc >= keep_threshold:
                    kept.append((s, g, f, sc))
                    n_ok += 1
                else:
                    stats["judge_fail"] += 1
                    feedback[s["id"] if mode == "M2" else g] = why
            stats["rounds"].append({"kind": kind, "round": rnd, "calls": len(jobs), "candidates": len(cands),
                                    "kept": n_ok})
            log(f"{mode} {kind} round {rnd}: calls {len(jobs)}, candidates {len(cands)}, kept {n_ok}, total {len(kept)}")
        rng.shuffle(kept)
        stats[f"{kind}_short"] = max(0, n_per_label - len(kept))
        for s, g, f, sc in kept[:n_per_label]:
            i = start_index + len(kept_rows)
            row = make_row({k: v for k, v in s.items() if k != "_diag"}, f, y, f"syn_{out_prefix}_{i:05d}")
            kept_rows.append(row)
            prov.append({"id": row["id"], "arm": out_prefix, "seed_id": s["id"], "seed_kind": kind,
                         "seed_p": s["_diag"]["p"], "cluster": g, "judge": sc})
    return kept_rows, prov, stats


# ---------------- M3 clustering + analysis ----------------

def cluster_failures(failures, names, ok_rows_by_label, seed=0, kmax=6, log=print):
    """KMeans per kind on standardised log features (scaler fitted on the failures + reference rows)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from featurize import to_matrix
    ref = ok_rows_by_label[0] + ok_rows_by_label[1]
    Xref = to_matrix(ref + failures, names)
    mu, sd = Xref.mean(0), Xref.std(0) + 1e-9
    res = {"scaler": {"mu": mu.tolist(), "sd": sd.tolist()}, "names": names}
    for kind in ["FN", "FP"]:
        idx = [i for i, r in enumerate(failures) if r["_diag"]["kind"] == kind]
        Z = (to_matrix([failures[i] for i in idx], names) - mu) / sd
        best = None
        for k in range(2, kmax + 1):
            km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
            sub = np.random.default_rng(seed).choice(len(Z), min(3000, len(Z)), replace=False)
            s = silhouette_score(Z[sub], km.labels_[sub])
            log(f"{kind} k={k} silhouette {s:.3f}")
            if best is None or s > best[0]:
                best = (s, k, km)
        s, k, km = best
        groups = []
        for c in range(k):
            mem = [j for j, l in zip(range(len(idx)), km.labels_) if l == c]
            d = np.linalg.norm(Z[mem] - km.cluster_centers_[c], axis=1)
            groups.append({"members": mem, "centroid": km.cluster_centers_[c].tolist(),
                           "radius_p90": float(np.quantile(d, 0.9)), "size": len(mem)})
        res[kind] = {"k": k, "silhouette": float(s), "groups": groups, "index": idx}
    return res


def analyse_clusters(clusters, failures, names, ok_rows_by_label, seed=0, m=12, log=print):
    rng = random.Random(seed)
    for kind, label, wrong, y in [("FN", "illicit", "licit", 1), ("FP", "licit", "illicit", 0)]:
        pool = [failures[i] for i in clusters[kind]["index"]]
        med_ok = {k: float(np.median([r["state"]["features"][k] for r in ok_rows_by_label[y]])) for k in names}
        med_other = {k: float(np.median([r["state"]["features"][k] for r in ok_rows_by_label[1 - y]])) for k in names}
        for g in clusters[kind]["groups"]:
            ex = [pool[j] for j in rng.sample(g["members"], min(m, len(g["members"])))]
            recs = "\n".join(json.dumps({"p": round(r["_diag"]["p"], 3), "features": r["state"]["features"]},
                                        separators=(",", ":")) for r in ex)
            prompt = ANALYSIS_PROMPT.format(m=len(ex), kind=kind, label=label, wrong=wrong, records=recs,
                                            med_ok=_compact({k: round(v, 6) for k, v in med_ok.items()}),
                                            med_other=_compact({k: round(v, 6) for k, v in med_other.items()}))
            try:
                d = llm.extract_json(llm.claude(prompt, max_tokens=1500, tag=f"M3_analysis_{kind}", temperature=0.3))
                g.update(analysis=d.get("analysis", ""), pattern=d.get("pattern", ""), strategy=d.get("strategy", ""))
            except Exception as e:   # noqa: BLE001
                g.update(analysis=f"error {e}", pattern=f"{kind} records of this cluster", strategy="vary amounts and counts")
            log(f"{kind} cluster size {g['size']}: {g['pattern'][:160]}")
    return clusters
