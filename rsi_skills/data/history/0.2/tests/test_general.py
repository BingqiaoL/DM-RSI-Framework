"""Tests for the general data-generation skill. No network, no GPU, no LLM; about a minute on a laptop.

  python tests/test_general.py
Unit: constraint language (repair -> check passes; rules hold on real rows), allocation, every generation method,
dedup / leak / copy detection, CLLM catches flipped labels, refuse-overwrite, spot-check status, A/B bootstrap.
End to end (CLI, temp dir): toy table -> run.py (all methods) -> retrain toy model -> ab_compare -> quality_report
-> learning_record; and the Elliptic++ config on the real 2,000-row fixture with fake predictions.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "examples"))
PY = sys.executable
FIX = HERE.parent / "data_generation" / "tests" / "fixtures" / "sample2000.jsonl"

import generate  # noqa: E402
import quality  # noqa: E402
import spotcheck  # noqa: E402
import toy  # noqa: E402
from ab_compare import compare  # noqa: E402
from schema import DataSpec, read_rows  # noqa: E402
from weakness import Types, build  # noqa: E402

RESULTS = []


def test(fn):
    try:
        fn()
        RESULTS.append((fn.__name__, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((fn.__name__, f"FAIL {type(e).__name__}: {e}"))
    return fn


def sh(*args):
    r = subprocess.run([PY, *map(str, args)], cwd=HERE, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{args[0]} failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    return r.stdout


TMP = Path(tempfile.mkdtemp(prefix="dg_general_"))
toy.make(TMP / "toy")
toy.fit(TMP / "toy/train.csv", f"{TMP}/toy/pool.csv,{TMP}/toy/val.csv,{TMP}/toy/test.csv", TMP / "pred_base")
CFG = HERE / "configs/example_tabular.json"
SPEC = DataSpec(CFG)
TRAIN = read_rows(TMP / "toy/train.csv")
POOL = read_rows(TMP / "toy/pool.csv")
SPEC.fit(TRAIN + POOL)


@test
def rules_hold_on_real_rows():
    for r in TRAIN[:500]:
        assert SPEC.check(SPEC.feats(r)) == [], SPEC.check(SPEC.feats(r))


@test
def repair_fixes_garbage_and_keeps_real():
    rng = np.random.default_rng(0)
    for _ in range(200):
        f = {k: float(rng.normal(0, 50)) for k in SPEC.names()}
        assert SPEC.check(SPEC.repair(f)) == [], SPEC.check(SPEC.repair(f))
    for r in TRAIN[:200]:
        f = SPEC.feats(r)
        g = SPEC.repair(f)
        assert all(abs(f[k] - g[k]) < 1e-6 for k in f)


@test
def allocation_sums_to_n():
    q = generate.allocate(101, {"a": 10, "b": 30, "c": 1})
    assert sum(q.values()) == 101 and q["b"] > q["a"] > q["c"]
    assert generate.allocate(9, {"a": 10, "b": 30, "c": 1}, "uniform") == {"a": 3, "b": 3, "c": 3}


def _fails():
    import diagnose
    pr = read_rows(TMP / "pred_base/pool.csv")
    p = np.array([float(r["p"]) for r in pr])
    fails, ok, _ = diagnose.diagnose(SPEC, POOL, p, 0.3)
    return fails, ok


FAILS, OK = _fails()
W = build(SPEC, FAILS, OK)


@test
def every_method_produces_valid_rows_with_provenance():
    for m in ["hard", "noise", "interp", "smote", "borderline"]:
        rows, prov, st = generate.generate(SPEC, m, 60, FAILS, TRAIN, W)
        assert len(rows) == len(prov) > 0, m
        assert all(SPEC.check(SPEC.feats(r)) == [] for r in rows), m
        if m in ("hard", "noise", "interp"):
            seeds = {SPEC.id(r) for r in FAILS}
            assert all(p["seed_id"] in seeds for p in prov), m      # seeds are real failures
            kinds = {r["_diag"]["kind"]: SPEC.y(r) for r in FAILS}
            by = {SPEC.id(r): SPEC.y(r) for r in FAILS}
            assert all(SPEC.y(r) == by[p["seed_id"]] for r, p in zip(rows, prov)), m   # label kept
            assert kinds
        if m in ("smote", "borderline"):
            assert all(SPEC.y(r) == 1 for r in rows)


@test
def type_filter_and_external():
    rows, prov, st = generate.generate(SPEC, "noise", 30, FAILS, TRAIN, W, types=["FN0"])
    assert {p["type"] for p in prov} == {"FN0"}
    ext = [dict(r, _seed_id=SPEC.id(r)) for r in FAILS[:5]]
    rows, prov, st = generate.generate(SPEC, "external", 0, external=ext)
    assert len(rows) == 5 and prov[0]["seed_id"] == SPEC.id(FAILS[0])


@test
def dedup_and_leak_detection():
    val = read_rows(TMP / "toy/val.csv")
    syn = [SPEC.make_row(TRAIN[0], SPEC.feats(val[0]), SPEC.y(val[0]), "syn_leak"),
           SPEC.make_row(TRAIN[0], SPEC.feats(TRAIN[1]), SPEC.y(TRAIN[1]), "syn_copy"),
           SPEC.make_row(TRAIN[0], SPEC.feats(TRAIN[1]), SPEC.y(TRAIN[1]), "syn_copy2")]
    kept, flags, summ, _ = quality.run_checks(SPEC, syn, {}, TRAIN + POOL, val, ["rules", "dedup"], ["dedup"])
    assert summ["leak_eval"] == 1 and summ["dup_internal"] == 1 and summ["synthetic_copy_of_real"] == 2
    assert kept == []


@test
def cllm_catches_flipped_labels():
    rng = np.random.default_rng(1)
    spec = DataSpec({"id": "id", "label": "y", "features": {"columns": ["a", "b", "c"]}, "transform": "none",
                     "constraints": {"nonneg": "auto"}})
    real = [{"id": f"r{i}", "a": float(a), "b": float(b), "c": float(c), "y": int(a > 0.5)}
            for i, (a, b, c) in enumerate(rng.random((3000, 3)))]
    spec.fit(real)
    clear = [r for r in real if abs(r["a"] - 0.5) > 0.3][:60]
    syn = [spec.make_row(r, spec.feats(r), 1 - r["y"], f"syn_flip_{i}") for i, r in enumerate(clear)]
    syn += [spec.make_row(r, spec.feats(r), r["y"], f"syn_keep_{i}") for i, r in enumerate(clear)]
    prov = {spec.id(s): {"seed_id": r["id"]} for s, r in zip(syn, clear + clear)}
    kept, flags, summ, _ = quality.run_checks(spec, syn, prov, real, [], ["cllm"], ["cllm"])
    g = {f["id"]: f["cllm_group"] for f in flags}
    flip_hard = np.mean([g[f"syn_flip_{i}"] == "hard" for i in range(len(clear))])
    keep_hard = np.mean([g[f"syn_keep_{i}"] == "hard" for i in range(len(clear))])
    assert flip_hard > 0.9 and keep_hard < 0.05, (flip_hard, keep_hard)
    kept_ids = {spec.id(r) for r in kept}
    assert sum(i.startswith("syn_flip") for i in kept_ids) <= 0.1 * len(clear) and len(kept_ids) >= 0.9 * len(clear)


@test
def regions_are_disjoint_and_cover():
    T = Types(W)
    reg = T.region(SPEC.matrix(read_rows(TMP / "toy/test.csv")))
    assert set(reg) <= set(T.keys) | {"other"} and len(reg) > 0


@test
def spotcheck_status_reads_verdicts():
    p = TMP / "sc.csv"
    p.write_text("id,verdict\na,ok\nb,wrong_label\nc,maybe\n")
    s = spotcheck.status(p)
    assert s["filled"] == 2 and not s["done"] and s["invalid"] == ["maybe"]


@test
def ab_bootstrap_detects_a_real_gain_and_not_noise():
    import pandas as pd
    rng = np.random.default_rng(0)
    y = (rng.random(3000) < 0.1).astype(int)
    base = np.clip(0.1 + 0.3 * y + rng.normal(0, 0.25, 3000), 0, 1)
    good = np.clip(0.1 + 0.6 * y + rng.normal(0, 0.25, 3000), 0, 1)
    same = np.clip(base + rng.normal(0, 0.01, 3000), 0, 1)
    df = lambda p: pd.DataFrame({"id": [f"i{i}" for i in range(3000)], "y": y, "p": p})  # noqa: E731
    _, sig, _, _ = compare({"A": (df(base), None), "B": (df(good), None), "C": (df(same), None)}, "A", boot=200)
    s = sig.set_index(["run", "metric"])
    assert s.loc[("B", "AUPRC"), "significant"] and s.loc[("B", "AUPRC"), "diff"] > 0
    assert not s.loc[("C", "AUPRC"), "significant"]


@test
def end_to_end_toy_cli():
    R, T = TMP / "run", TMP / "toy"
    sh("run.py", "--config", CFG, "--train", T / "train.csv", "--pool", T / "pool.csv", "--pool_pred", TMP / "pred_base/pool.csv",
       "--val_pred", TMP / "pred_base/val.csv", "--eval", f"{T}/val.csv,{T}/test.csv", "--methods", "hard,interp", "--n", "200",
       "--out", R)
    for m in ["hard", "interp"]:
        assert (R / f"train/{m}/train.csv").exists() and (R / f"verified/{m}/spotcheck.csv").exists()
        rep = json.loads((R / f"train/{m}/build_report.json").read_text())
        assert rep["ok"] and rep["rows"] == rep["base"] + rep["added"] and rep["base"] == len(TRAIN)
    sh("run.py", "--config", CFG, "--train", T / "train.csv", "--pool", T / "pool.csv", "--pool_pred", TMP / "pred_base/pool.csv",
       "--val_pred", TMP / "pred_base/val.csv", "--methods", "hard", "--n", "200", "--out", R)   # resume: reuses outputs
    toy.fit(R / "train/interp/train.csv", f"{T}/val.csv,{T}/test.csv", TMP / "pred_interp")
    toy.fit(T / "train.csv", f"{T}/val.csv,{T}/test.csv", TMP / "pred_base2")
    sh("ab_compare.py", "--runs", f"base={TMP}/pred_base2/test.csv:{TMP}/pred_base2/val.csv,interp={TMP}/pred_interp/test.csv:{TMP}/pred_interp/val.csv",
       "--baseline", "base", "--config", CFG, "--rows", T / "test.csv", "--weakness", R / "diag/weakness.json", "--boot", "100",
       "--out", TMP / "ab")
    assert (TMP / "ab/significance.csv").exists()
    sh("quality_report.py", "--name", "interp", "--gen", R / "arms/interp/stats.json", "--quality", R / "verified/interp/quality_summary.json",
       "--spotcheck", R / "verified/interp/spotcheck.csv", "--significance", TMP / "ab/significance.csv", "--out", TMP / "qr.md")
    assert "待人工抽检" in (TMP / "qr.md").read_text()
    sh("learning_record.py", "--title", "toy", "--diagnosis", R / "diag/diagnosis.json", "--weakness", R / "diag/weakness.json",
       "--significance", TMP / "ab/significance.csv", "--out", TMP / "lr.md")
    try:
        sh("learning_record.py", "--title", "toy", "--out", TMP / "lr.md")
        raise AssertionError("overwrote a learning record")
    except RuntimeError:
        pass


@test
def end_to_end_elliptic_fixture():
    if not FIX.exists():
        raise AssertionError(f"fixture missing: {FIX}")
    rows = read_rows(FIX)
    train, pool = rows[:1000], rows[1000:]
    E = TMP / "ell"
    E.mkdir()
    for name, rs in [("train", train), ("pool", pool)]:
        (E / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    rng = np.random.default_rng(0)
    with open(E / "pool_pred.csv", "w") as f:       # fake model: noisy scores
        f.write("id,y,p\n")
        for r in pool:
            y = int(r["meta"]["y"])
            f.write(f"{r['id']},{y},{float(np.clip(0.2 + 0.4 * y + rng.normal(0, 0.25), 0, 1)):.4f}\n")
    sh("run.py", "--config", HERE / "configs/elliptic_addr.json", "--train", E / "train.jsonl", "--pool", E / "pool.jsonl",
       "--pool_pred", E / "pool_pred.csv", "--thr", "0.5", "--methods", "hard,noise,interp,smote", "--n", "100",
       "--checks", "rules,dedup,distance,cllm", "--out", E / "run")
    spec = DataSpec(HERE / "configs/elliptic_addr.json", train)
    for m in ["hard", "noise", "interp", "smote"]:
        out = read_rows(E / f"run/arms/{m}/synthetic.jsonl")
        assert out and all(spec.check(spec.feats(r)) == [] for r in out), m
        r = out[0]
        assert set(r) == set(train[0]) and set(r["state"]["features"]) == set(train[0]["state"]["features"])
        assert r["target"] == ({"yes": 1.0, "no": 0.0} if r["meta"]["y"] == 1 else {"yes": 0.0, "no": 1.0})


if __name__ == "__main__":
    w = max(len(n) for n, _ in RESULTS)
    for n, s in RESULTS:
        print(f"{n:<{w}}  {s}")
    bad = [n for n, s in RESULTS if s != "ok"]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} passed" + (f"; FAILED: {bad}" if bad else ""))
    sys.exit(1 if bad else 0)
