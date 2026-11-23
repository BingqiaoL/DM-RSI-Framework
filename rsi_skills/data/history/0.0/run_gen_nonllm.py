"""C1 (SMOTE), M1 (Borderline-SMOTE-1) and C2 (real failures) -- no LLM. CPU (login node, jev env).
  python run_gen_nonllm.py --train T.jsonl --failures F.jsonl --out ARMS_DIR [--n 2000]
Writes ARMS_DIR/<arm>/{synthetic.jsonl, provenance.jsonl, stats.json}. Refuses to overwrite.
"""
import argparse
import json
import random
from pathlib import Path

import gen_smote
from featurize import feature_names

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--failures", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--arms", default="C1,M1,C2")
a = ap.parse_args()

train = [json.loads(l) for l in open(a.train)]
names = feature_names(train[0])
out = Path(a.out)


def save(arm, rows, prov, stats):
    d = out / arm
    if d.exists():
        raise SystemExit(f"{d} exists, not overwriting")
    d.mkdir(parents=True)
    with open(d / "synthetic.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(d / "provenance.jsonl", "w") as f:
        for p in prov:
            f.write(json.dumps(p) + "\n")
    (d / "stats.json").write_text(json.dumps(stats, indent=1))
    print(arm, len(rows), json.dumps(stats)[:400])


arms = a.arms.split(",")
if "C1" in arms:
    save("C1", *gen_smote.generate(train, names, a.n, "smote", seed=0, arm="C1"))
if "M1" in arms:
    save("M1", *gen_smote.generate(train, names, a.n, "borderline", seed=0, arm="M1"))
if "C2" in arms:
    fails = [json.loads(l) for l in open(a.failures)]
    rng = random.Random(0)
    rows, prov, short = [], [], {}
    # FN/2 + FP/2; if one kind has fewer than n/2 rows (FP: 879 in the json pool), take all of it and fill with the
    # other kind so every arm still adds exactly n rows (label mix recorded in stats).
    n_fp = min(a.n // 2, sum(r["_diag"]["kind"] == "FP" for r in fails))
    want = {"FP": n_fp, "FN": a.n - n_fp}
    for kind in ["FN", "FP"]:
        pool = [r for r in fails if r["_diag"]["kind"] == kind]
        take = rng.sample(pool, min(want[kind], len(pool)))
        short[kind] = want[kind] - len(take)
        for r in take:
            d = {k: v for k, v in r.items() if k != "_diag"}
            rows.append(d)   # real rows keep their real id (they are train-period rows outside sub40k)
            prov.append({"id": d["id"], "arm": "C2", "seed_id": d["id"], "seed_kind": kind, "seed_p": r["_diag"]["p"]})
    save("C2", rows, prov, {"method": "real failures", "n": len(rows), "short": short})
