"""Top up an LLM arm that came out short (cost guard hit): generate only the missing rows of one kind and write them to
<arm>/topup/{synthetic,provenance}.jsonl with ids continuing after the existing ones. merge_topup() then writes
<arm>/synthetic_full.jsonl (existing + top-up; the original files are never modified).
  python topup_llm.py --arm_dir ARMS/M3 --mode M3 --kind FP --n 655 --failures F --keep_threshold 5
"""
import argparse
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--arm_dir", required=True)
ap.add_argument("--mode", required=True, choices=["M2", "M3"])
ap.add_argument("--kind", required=True, choices=["FN", "FP"])
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--failures", required=True)
ap.add_argument("--keep_threshold", type=int, default=5)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--seed", type=int, default=1, help="different from the first run's seed 0, so new seeds are drawn")
a = ap.parse_args()
d = Path(a.arm_dir)
os.environ.setdefault("RSI_LLM_LEDGER", str(d.parent / f"llm_usage_{a.mode}_topup.jsonl"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_llm  # noqa: E402
from featurize import feature_names  # noqa: E402

t = d / "topup"
if (t / "synthetic.jsonl").exists():
    raise SystemExit(f"{t}/synthetic.jsonl exists, not overwriting")
t.mkdir(parents=True, exist_ok=True)
fails = [json.loads(l) for l in open(a.failures)]
names = feature_names(fails[0])
existing = [json.loads(l) for l in open(d / "synthetic.jsonl")]
cl = json.loads((d / "clusters.json").read_text()) if a.mode == "M3" else None
rows, prov, stats = gen_llm.generate(fails, names, a.n, a.mode, a.mode, seed=a.seed, clusters=cl, workers=a.workers,
                                     keep_threshold=a.keep_threshold, kinds=(a.kind,), start_index=len(existing))
ids = {r["id"] for r in existing}
assert not ids & {r["id"] for r in rows}
for fn, xs in [("synthetic.jsonl", rows), ("provenance.jsonl", prov)]:
    with open(t / fn, "w") as f:
        for x in xs:
            f.write(json.dumps(x) + "\n")
(t / "stats.json").write_text(json.dumps(stats, indent=1))
full = existing + rows
with open(d / "synthetic_full.jsonl", "w") as f:
    for r in full:
        f.write(json.dumps(r) + "\n")
print(f"top-up {len(rows)} rows; full {len(full)}; stats {json.dumps({k: v for k, v in stats.items() if k != 'rounds'})}")
