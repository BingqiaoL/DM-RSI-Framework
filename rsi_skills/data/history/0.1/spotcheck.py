"""Human spot-check sheet for generated rows (the last verification layer).

  python spotcheck.py --rows OUT/M2/verified.jsonl --flags OUT/M2/flags.jsonl --provenance ARMS/M2
         --real_rows train_sub40k.jsonl,pool.jsonl --n 50 --out OUT/M2/spotcheck_50.jsonl

Writes two views of the same stratified sample (half per label when possible):
  spotcheck_50.jsonl  full record: all features, label, seed, judge score, verification flags;
  spotcheck_50.csv    the sheet to FILL IN (opens in Excel / Numbers): one line per row with what changed against the
                      seed ("feature: seed value → new value"), a few key features, judge score, CLLM group, and two
                      empty columns: verdict (ok / wrong_label / unrealistic / duplicate) and note.
An existing sheet is never overwritten: if the .jsonl is already there it is reused and only a missing .csv is added.
quality_report.py reads the verdicts back (the .csv if it has any, else the .jsonl): until every row has a valid
verdict the report says "待人工抽检"; anything outside the four verdicts is listed as invalid.
"""
import argparse
import csv
import json
import random
from pathlib import Path

VERDICTS = ["ok", "wrong_label", "unrealistic", "duplicate"]
KEY_FEATURES = ["total_txs", "num_txs_as_sender", "num_txs_as_receiver", "lifetime_in_blocks", "first_block_appeared_in",
                "btc_sent_total", "btc_received_total", "fees_total", "transacted_w_address_total"]
CSV_COLUMNS = ["id", "label", "source", "seed_id", "n_changed", "changes_vs_seed", "key_features", "judge", "cllm_group",
               "cllm_conf", "verdict", "note"]
MAX_CHANGES = 15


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


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    return str(int(v)) if v.is_integer() and abs(v) < 1e15 else f"{v:.6g}"


def _source(d, p):
    """One phrase on where the row comes from."""
    if p.get("partner_id") is not None:
        return f"插值（SMOTE）：种子与同类近邻 {p['partner_id']} 之间，λ={float(p.get('lam', 0)):.2f}"
    if d.get("seed_id") == d["id"]:
        return f"真实样本（{d.get('seed_kind') or '诊断池'}），未改动"
    kind = d.get("seed_kind") or p.get("seed_kind")
    s = f"LLM 生成，种子是真实 {kind}" if kind else "LLM 生成"
    if d.get("cluster") is not None:
        s += f"，簇 {kind}{d['cluster']}"
    return s


def csv_rows(sheet, real_feats=None, prov=None):
    """Readable lines for the fill-in sheet. real_feats: {real id: features} for the diff against the seed."""
    real_feats, prov = real_feats or {}, prov or {}
    out = []
    for d in sheet:
        f, p = d["features"], prov.get(d["id"], {})
        seed = real_feats.get(d.get("seed_id")) if d.get("seed_id") != d["id"] else None
        if seed is not None:
            ch = [(k, seed.get(k), v) for k, v in f.items() if k in seed and abs(float(v) - float(seed[k])) > 1e-12 * max(1.0, abs(float(seed[k])))]
            txt = "; ".join(f"{k}: {_num(a)} → {_num(b)}" for k, a, b in ch[:MAX_CHANGES])
            if len(ch) > MAX_CHANGES:
                txt += f"; …（另有 {len(ch) - MAX_CHANGES} 项，见 .jsonl）"
            n_ch = len(ch)
        elif d.get("seed_id") == d["id"]:
            txt, n_ch = "（真实样本，无改动）", 0
        else:
            txt, n_ch = "（没有种子的特征可比）", ""
        keys = [k for k in KEY_FEATURES if k in f] or list(f)[:8]
        v = d.get("verification", {})
        out.append({"id": d["id"], "label": d["label"], "source": _source(d, p), "seed_id": d.get("seed_id") or "",
                    "n_changed": n_ch, "changes_vs_seed": txt, "key_features": "; ".join(f"{k}={_num(f[k])}" for k in keys),
                    "judge": "" if d.get("judge") is None else d["judge"], "cllm_group": v.get("cllm_group", ""),
                    "cllm_conf": "" if v.get("cllm_conf") is None else f"{v['cllm_conf']:.3f}",
                    "verdict": d.get("verdict", ""), "note": d.get("note", "")})
    return out


def write_csv(path, sheet, real_feats=None, prov=None):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:      # BOM: Excel shows the Chinese text correctly
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(csv_rows(sheet, real_feats, prov))


def ensure_sheets(jsonl_path, make, real_feats=None, prov=None, log=print):
    """Never overwrites: reuse an existing .jsonl sheet (else write make()), add the .csv only if it is missing.
    Returns the sheet (list of dicts)."""
    jsonl_path = Path(jsonl_path)
    csv_path = jsonl_path.with_suffix(".csv")
    if jsonl_path.exists():
        sheet = read(jsonl_path)
        log(f"{jsonl_path} exists: kept as is (not re-sampled)")
    else:
        sheet = make()
        with open(jsonl_path, "w") as f:
            f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in sheet)
    if csv_path.exists():
        log(f"{csv_path} exists: kept as is")
    else:
        write_csv(csv_path, sheet, real_feats, prov)
    return sheet


def _read_verdicts(path):
    path = Path(path)
    if path.suffix == ".csv":
        with open(path, newline="", encoding="utf-8-sig") as f:
            return [(r.get("id", ""), (r.get("verdict") or "")) for r in csv.DictReader(f)]
    return [(r.get("id", ""), (r.get("verdict") or "")) for r in read(path)]


def status(path):
    """(n, n_done, counts by verdict, invalid) of a spot-check sheet; None if there is no sheet.
    path: the .jsonl (or .csv). The sibling .csv is used when it holds at least one verdict, else the .jsonl.
    n_done counts valid verdicts only; invalid = [(id, text)] for anything outside VERDICTS."""
    path = Path(path)
    cands = [p for p in [path.with_suffix(".csv"), path.with_suffix(".jsonl")] if p.exists()]
    if not cands:
        return None
    rows = _read_verdicts(cands[0])
    for p in cands:
        got = _read_verdicts(p)
        if any(v.strip() for _, v in got):
            rows = got
            break
    c, invalid = {}, []
    for i, v in rows:
        v = v.strip().lower()
        if not v:
            continue
        if v in VERDICTS:
            c[v] = c.get(v, 0) + 1
        else:
            invalid.append((i, v))
    return len(rows), sum(c.values()), c, invalid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--flags", default="")
    ap.add_argument("--provenance", default="", help="arm dir with provenance.jsonl (and topup/provenance.jsonl)")
    ap.add_argument("--real_rows", default="", help="comma list of jsonl with the real rows (seeds), for the diff column")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", required=True, help="the .jsonl sheet; the .csv is written beside it")
    a = ap.parse_args()
    from verify import load_provenance
    prov = load_provenance(a.provenance) if a.provenance else {}
    flags = {d["id"]: d for d in read(a.flags)} if a.flags else {}
    real = {}
    for p in [x for x in a.real_rows.split(",") if x]:
        for r in read(p):
            real[r["id"]] = r["state"]["features"]
    sheet = ensure_sheets(a.out, lambda: make_sheet(read(a.rows), flags, prov, a.n), real, prov)
    print(f"{len(sheet)} rows; fill the 'verdict' column of {Path(a.out).with_suffix('.csv')} with one of {VERDICTS}")


if __name__ == "__main__":
    main()
