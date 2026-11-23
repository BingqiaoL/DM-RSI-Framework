"""Diagnosis pool = train rows (steps 1-29) that are NOT in train_sub40k (the rows the C0 models never saw).
CPU only (login node, jev env). Refuses to overwrite.
  python make_pool.py <onejev_data_dir> <out_dir>
Writes <out_dir>/pool.jsonl (source order). Expected 169,438 - 40,000 = 129,438 rows.
"""
import json
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
dst = out / "pool.jsonl"
if dst.exists():
    sys.exit(f"{dst} exists, not overwriting")
sub = {json.loads(l)["id"] for l in open(src / "train_sub40k.jsonl")}
assert len(sub) == 40000, len(sub)
out.mkdir(parents=True, exist_ok=True)
n = n_ill = 0
steps = set()
with open(dst, "w") as f:
    for l in open(src / "train.jsonl"):
        r = json.loads(l)
        if r["id"] in sub:
            continue
        f.write(l if l.endswith("\n") else l + "\n")
        n += 1
        n_ill += r["meta"]["y"]
        steps.add(r["meta"]["step"])
print(f"{dst}: {n:,} rows, {n_ill:,} illicit, steps {min(steps)}-{max(steps)}")
assert n == 129438 and max(steps) <= 29, "unexpected pool"
