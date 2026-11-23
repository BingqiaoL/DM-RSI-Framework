"""One command for the data side of a round: diagnose -> weakness types -> learnability -> generate -> check/filter
-> spot-check sheet -> training file -> quality report. Training the model and scoring it are NOT done here (they
depend on your model / cluster); afterwards run ab_compare.py on the predictions, then learning_record.py.

  python run.py --config C.json --train train.jsonl --pool pool.jsonl --pool_pred m_pool.csv --val_pred m_val.csv
         --eval val.jsonl,test.jsonl --methods hard,noise,interp --n 1000 --out RUN

Layout: RUN/diag/{failures,ok_sample}.jsonl, diagnosis.json, weakness.json, learnability.json;
        RUN/arms/<method>/{synthetic,provenance}.jsonl, stats.json;
        RUN/verified/<method>/{verified,flags}.jsonl, quality_summary.json, spotcheck.csv, quality_report.md;
        RUN/train/<method>/train.<fmt>, build_report.json.
Existing step outputs are reused (not recomputed, never overwritten), so a run can be resumed or extended with new
methods. --no_learnability skips the CLLM pass on real failures; --filter / --checks are passed to quality.py.
"""
import argparse
import json
from pathlib import Path


import build_train
import diagnose
import generate
import quality
import quality_report
import spotcheck
import weakness
from schema import DataSpec, read_rows, write_rows


def _dump(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--pool", required=True, help="labelled rows the model did not train on (diagnosis set)")
    ap.add_argument("--pool_pred", required=True)
    ap.add_argument("--val_pred", default="")
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--eval", default="", help="val/test rows (leak checks)")
    ap.add_argument("--methods", default="hard,noise,interp")
    ap.add_argument("--types", default="", help="target only these weakness types")
    ap.add_argument("--kinds", default="FN,FP")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--checks", default="rules,dedup,distance,discriminability,cllm")
    ap.add_argument("--filter", default="rules,dedup,cllm")
    ap.add_argument("--spot_n", type=int, default=50)
    ap.add_argument("--no_learnability", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    R = Path(a.out)
    spec = DataSpec(a.config)
    train = read_rows(a.train, spec.fmt)
    pool = read_rows(a.pool, spec.fmt)
    spec.fit(train + pool)
    ev = []
    for p in [x for x in a.eval.split(",") if x]:
        ev += read_rows(p, spec.fmt)
    log = {}

    # 1 diagnose
    D = R / "diag"
    if not (D / "failures.jsonl").exists():
        pr = diagnose.load_pred(a.pool_pred)
        pr["id"] = pr["id"].astype(str)
        p = pr.set_index("id").loc[[spec.id(r) for r in pool], "p"].values.astype(float)
        if a.thr is not None:
            thr = a.thr
        else:
            tv = diagnose.load_pred(a.val_pred)
            thr = diagnose.best_threshold(tv["y"].values.astype(int), tv["p"].values.astype(float))
        fails, ok, summ = diagnose.diagnose(spec, pool, p, thr)
        write_rows(D / "failures.jsonl", fails, "jsonl")
        write_rows(D / "ok_sample.jsonl", ok, "jsonl")
        _dump(D / "diagnosis.json", summ)
    fails, ok = read_rows(D / "failures.jsonl", "jsonl"), read_rows(D / "ok_sample.jsonl", "jsonl")
    diag = json.loads((D / "diagnosis.json").read_text())
    log["diagnosis"] = {k: diag[k] for k in ["FN", "FP", "threshold"]}

    # 2 weakness types (scaler of the spec = train + pool)
    if not (D / "weakness.json").exists():
        _dump(D / "weakness.json", weakness.build(spec, fails, ok, seed=a.seed))
    W = json.loads((D / "weakness.json").read_text())
    log["weakness"] = {t["key"]: t["size"] for t in W["types"]}

    # 3 learnability of the real failures (CLLM reference on real rows: train + pool)
    real = train + pool
    ref = None
    if not a.no_learnability and not (D / "learnability.json").exists():
        res, ref = quality.learnability(spec, real, fails, W)
        _dump(D / "learnability.json", res)

    # 4-6 per method
    types = [t for t in a.types.split(",") if t] or None
    for m in [x for x in a.methods.split(",") if x]:
        A, V, T = R / "arms" / m, R / "verified" / m, R / "train" / m
        if not (A / "synthetic.jsonl").exists():
            rows, prov, st = generate.generate(spec, m, a.n, fails, train, W, a.kinds.split(","), types, seed=a.seed)
            write_rows(A / "synthetic.jsonl", rows, "jsonl")
            write_rows(A / "provenance.jsonl", prov, "jsonl")
            _dump(A / "stats.json", st)
        syn = read_rows(A / "synthetic.jsonl", "jsonl")
        prov = {d["id"]: d for d in read_rows(A / "provenance.jsonl", "jsonl")}
        if not (V / "quality_summary.json").exists():
            kept, flags, summ, ref = quality.run_checks(spec, syn, prov, real, ev, a.checks.split(","),
                                                        [c for c in a.filter.split(",") if c], ref)
            write_rows(V / "flags.jsonl", flags, "jsonl")
            write_rows(V / "verified.jsonl", kept, "jsonl")
            (V / "removed_ids.txt").write_text("".join(f["id"] + "\n" for f in flags if f["removed"]))
            _dump(V / "quality_summary.json", summ)
        kept = read_rows(V / "verified.jsonl", "jsonl")
        sp = V / "spotcheck.csv"
        if not sp.exists() and kept:
            flags = {d["id"]: d for d in read_rows(V / "flags.jsonl", "jsonl")}
            seeds = {spec.id(r): r for r in fails + train}
            sheet = spotcheck.make(spec, kept, flags, prov, seeds, a.spot_n, a.seed)
            import csv
            with open(sp, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=spotcheck.COLS)
                w.writeheader()
                w.writerows(sheet)
        dst = T / f"train.{spec.fmt}"
        if not dst.exists():
            rows, rep = build_train.build(spec, train, kept, ev, a.seed)
            _dump(T / "build_report.json", rep)
            if rep["ok"]:
                write_rows(dst, rows, spec.fmt)
        rd = lambda p: json.loads(Path(p).read_text()) if Path(p).exists() else None  # noqa: E731
        md = quality_report.build(m, rd(A / "stats.json"), rd(V / "quality_summary.json"),
                                  spotcheck.status(sp), rd(D / "learnability.json"), rd(T / "build_report.json"))
        (V / "quality_report.md").write_text(md)
        q = rd(V / "quality_summary.json")
        log[m] = {"generated": q["n"], "kept": q["kept"], "train_file": str(dst) if dst.exists() else "NOT WRITTEN"}
    _dump(R / "run_summary.json", log)
    print(json.dumps(log, indent=1))
    return log


if __name__ == "__main__":
    main()
