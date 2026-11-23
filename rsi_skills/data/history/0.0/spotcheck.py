"""Human spot-check sheet for generated rows (the last verification layer).

  python spotcheck.py --rows OUT/M2/verified.jsonl --flags OUT/M2/flags.jsonl --provenance ARMS/M2 --n 50 --out OUT/M2/spotcheck_50.jsonl

Writes a stratified sample (half per label when possible) with features, label, seed, judge score and verification
flags, plus empty fields for the reviewer: "verdict" (ok / wrong_label / unrealistic / duplicate) and "note".
quality_report.py reads the file back: until every row has a verdict the report says "待人工抽检".
"""
import argparse
import json
import random
from pathlib import Path

VERDICTS = ["ok", "wrong_label", "unrealistic", "duplicate"]


def read(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def make_sheet(rows, flags_by_id, prov, n=50, seed=0):
    rng = random.Random(seed)
    by = {}
    for r in rows:
        by.setdefault(int(r["meta"]["y"]), []).append(r)
    labels = sorted(by)
    take = {l: min(len(by[l]), n // len(labels)) for l in labels}
    rest = n - sum(take.values())
    for l in labels:
        extra = min(rest, len(by[l]) - take[l])
        take[l] += extra
        rest -= extra
    out = []
    for l in labels:
        for r in rng.sample(by[l], take[l]):
            p = prov.get(r["id"], {})
            fl = flags_by_id.get(r["id"], {})
            out.append({"id": r["id"], "label": "illicit" if l == 1 else "licit", "features": r["state"]["features"],
                        "seed_id": p.get("seed_id"), "seed_kind": p.get("seed_kind"), "judge": p.get("judge"),
                        "cluster": p.get("cluster"),
                        "verification": {k: v for k, v in fl.items() if k not in ("id", "y", "seed_id")},
                        "verdict": "", "note": ""})
    rng.shuffle(out)
    return out


def status(path):
    """(n, n_done, counts by verdict) of a spot-check sheet."""
    if not Path(path).exists():
        return None
    rows = read(path)
    done = [r for r in rows if r.get("verdict")]
    c = {}
    for r in done:
        c[r["verdict"]] = c.get(r["verdict"], 0) + 1
    return len(rows), len(done), c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--flags", default="")
    ap.add_argument("--provenance", default="", help="arm dir with provenance.jsonl (and topup/provenance.jsonl)")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from verify import load_provenance
    prov = load_provenance(a.provenance) if a.provenance else {}
    flags = {d["id"]: d for d in read(a.flags)} if a.flags else {}
    sheet = make_sheet(read(a.rows), flags, prov, a.n)
    with open(a.out, "w") as f:
        for d in sheet:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"wrote {len(sheet)} rows to {a.out}; fill 'verdict' with one of {VERDICTS}")


if __name__ == "__main__":
    main()
