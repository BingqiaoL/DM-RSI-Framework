"""Step 5 - human spot-check sheet (stratified by label) and reading the verdicts back.

One line per sampled row: label, method, seed id, the features that changed against the seed (old -> new, largest
relative change first), the quality flags, and two empty columns to fill: verdict (ok / wrong_label / unrealistic /
duplicate) and note. Never overwrites an existing sheet (it may already hold human verdicts).
status(path) -> {"done": bool, "counts": {...}, "ok_rate": x, "invalid": [...]}; pass mark used in the report: ok >= 90%.
"""
import csv
import json
import random
from pathlib import Path


VERDICTS = ["ok", "wrong_label", "unrealistic", "duplicate"]
COLS = ["id", "label", "method", "type", "seed_id", "n_changed", "changes_vs_seed", "flags", "verdict", "note"]


def make(spec, rows, flags, prov, seeds, n=50, seed=0, max_changes=12):
    rng = random.Random(seed)
    by = {}
    for r in rows:
        by.setdefault(spec.y(r), []).append(r)
    labs = sorted(by)
    take = {l: min(len(by[l]), n // max(1, len(labs))) for l in labs}
    rest = n - sum(take.values())
    for l in labs:
        extra = min(rest, len(by[l]) - take[l])
        take[l] += extra
        rest -= extra
    out = []
    for l in labs:
        for r in rng.sample(by[l], take[l]):
            i = spec.id(r)
            p, fl = prov.get(i, {}), flags.get(i, {})
            f = spec.feats(r)
            ch = []
            s = seeds.get(p.get("seed_id"))
            if s is not None:
                sf = spec.feats(s)
                diffs = [(abs(f[k] - sf[k]) / (abs(sf[k]) + 1e-9), k) for k in f if f[k] != sf[k]]
                ch = [f"{k}: {sf[k]:.6g} -> {f[k]:.6g}" for _, k in sorted(diffs, reverse=True)]
            out.append({"id": i, "label": l, "method": p.get("method", ""), "type": p.get("type", ""),
                        "seed_id": p.get("seed_id", ""), "n_changed": len(ch),
                        "changes_vs_seed": "; ".join(ch[:max_changes]) + (" ..." if len(ch) > max_changes else ""),
                        "flags": json.dumps({k: v for k, v in fl.items() if k not in ("id", "y", "seed_id")}),
                        "verdict": "", "note": ""})
    rng.shuffle(out)
    return out


def status(path):
    if not Path(path).exists():
        return {"exists": False, "done": False}
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    v = [r.get("verdict", "").strip() for r in rows]
    counts = {k: v.count(k) for k in VERDICTS}
    invalid = sorted({x for x in v if x and x not in VERDICTS})
    filled = sum(counts.values())
    return {"exists": True, "rows": len(rows), "filled": filled, "done": filled == len(rows) and len(rows) > 0,
            "counts": counts, "invalid": invalid, "ok_rate": counts["ok"] / filled if filled else None}
