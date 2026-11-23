"""M2 (LLM2LLM-style) and M3 (PaDA-style) generation on the Mac (API keys stay local).
  python run_gen_llm.py --failures failures.jsonl --ok ok_sample.jsonl --out ARMS_DIR [--n 2000] [--arms M2,M3]
Writes ARMS_DIR/<arm>/{synthetic.jsonl, provenance.jsonl, stats.json} (+ M3/clusters.json) and llm_usage.jsonl.
Refuses to overwrite an arm directory.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--failures", required=True)
ap.add_argument("--ok", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--arms", default="M2,M3")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--keep_threshold", type=int, default=7, help="judge score to keep (calibrated on real rows)")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("RSI_LLM_LEDGER", str(out / "llm_usage.jsonl"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_llm  # noqa: E402
import llm  # noqa: E402
from featurize import feature_names  # noqa: E402

fails = [json.loads(l) for l in open(a.failures)]
ok = [json.loads(l) for l in open(a.ok)]
names = feature_names(fails[0])
ok_by = {0: [r for r in ok if r["meta"]["y"] == 0], 1: [r for r in ok if r["meta"]["y"] == 1]}
logf = open(out / "gen_llm.log", "a")


def log(s):
    line = f"{time.strftime('%H:%M:%S')} {s}"
    print(line, flush=True)
    logf.write(line + "\n")
    logf.flush()


def save(arm, rows, prov, stats):
    d = out / arm
    d.mkdir(parents=True, exist_ok=True)
    for fn in ["synthetic.jsonl", "provenance.jsonl"]:
        if (d / fn).exists():
            raise SystemExit(f"{d / fn} exists, not overwriting")
    with open(d / "synthetic.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(d / "provenance.jsonl", "w") as f:
        for p in prov:
            f.write(json.dumps(p) + "\n")
    (d / "stats.json").write_text(json.dumps(stats, indent=1))
    log(f"{arm}: saved {len(rows)} rows; {json.dumps(stats)[:300]}")


arms = a.arms.split(",")
if "M2" in arms:
    log("M2 start")
    save("M2", *gen_llm.generate(fails, names, a.n // 2, "M2", "M2", workers=a.workers, log=log,
                                  keep_threshold=a.keep_threshold))
if "M3" in arms:
    log("M3 clustering")
    d3 = out / "M3"
    d3.mkdir(parents=True, exist_ok=True)
    cpath = d3 / "clusters.json"
    if cpath.exists():
        cl = json.loads(cpath.read_text())
        log("reusing clusters.json")
    else:
        cl = gen_llm.cluster_failures(fails, names, ok_by, log=log)
        cl = gen_llm.analyse_clusters(cl, fails, names, ok_by, log=log)
        cpath.write_text(json.dumps(cl, indent=1))
    save("M3", *gen_llm.generate(fails, names, a.n // 2, "M3", "M3", clusters=cl, workers=a.workers, log=log,
                                  keep_threshold=a.keep_threshold))
log("usage: " + json.dumps(llm.usage_summary(out / "llm_usage.jsonl")))
