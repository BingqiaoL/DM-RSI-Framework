"""Failure clustering on its own (weakness types), without generating anything.

  python cluster.py --failures DIAG/failures.jsonl --ok DIAG/ok_sample.jsonl --out DIAG/clusters.json [--no_llm]

FN and FP rows are clustered separately (KMeans on standardised log features, k chosen by silhouette); then, unless
--no_llm, Claude reads 12 members of each cluster against correctly classified rows and writes the error pattern and
a generation strategy (about one API call per cluster; needs ~/.config/rsi/api_keys.env). Same functions and defaults
as the M3 arm (gen_llm.cluster_failures / analyse_clusters), so the file can be passed on:
  * verify.py learnability --clusters ...   which clusters conflict with the real labels (do not target those);
  * run_gen_llm.py --arms M3                reuses ARMS/M3/clusters.json if it is already there (copy it in);
  * report.py --clusters ...                recall / false-positive rate per cluster region on test.
Refuses to overwrite --out.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--failures", required=True)
ap.add_argument("--ok", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--no_llm", action="store_true", help="cluster only; no pattern / strategy text, no API call")
ap.add_argument("--kmax", type=int, default=6)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
out = Path(a.out)
if out.exists():
    raise SystemExit(f"{out} exists, not overwriting")
out.parent.mkdir(parents=True, exist_ok=True)
if not a.no_llm:
    os.environ.setdefault("RSI_LLM_LEDGER", str(out.parent / "llm_usage.jsonl"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_llm  # noqa: E402
from featurize import feature_names  # noqa: E402

fails = [json.loads(l) for l in open(a.failures)]
ok = [json.loads(l) for l in open(a.ok)]
names = feature_names(fails[0])
ok_by = {0: [r for r in ok if r["meta"]["y"] == 0], 1: [r for r in ok if r["meta"]["y"] == 1]}
cl = gen_llm.cluster_failures(fails, names, ok_by, seed=a.seed, kmax=a.kmax)
if not a.no_llm:
    cl = gen_llm.analyse_clusters(cl, fails, names, ok_by, seed=a.seed)
out.write_text(json.dumps(cl, indent=1))
show = [k for k in ["total_txs", "lifetime_in_blocks", "btc_sent_total", "btc_received_total"] if k in names]
for kind in ["FN", "FP"]:
    print(f"{kind}: k={cl[kind]['k']} silhouette {cl[kind]['silhouette']:.3f}")
    for g, grp in enumerate(cl[kind]["groups"]):
        rows = [fails[cl[kind]["index"][j]] for j in grp["members"]]
        med = {k: float(np.median([r["state"]["features"][k] for r in rows])) for k in show}
        print(f"  {kind}{g}: n={grp['size']} medians {json.dumps(med)}" + (f" | {grp.get('pattern', '')[:140]}" if grp.get("pattern") else ""))
