"""pytest -q   (no network, GPU or LLM; about a minute)."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from dgen import generate, quality, spotcheck, synthetic
from dgen.cli import main
from dgen.compare import compare
from dgen.data import SplitLocked, load_scores
from dgen.diagnose import failures
from dgen.recipe import RecipeError, normalize, spec_hash
from dgen.schema import DataSpec, read_rows
from dgen.weakness import Types, build

HERE = Path(__file__).resolve().parents[1]
SCHEMA = HERE / "configs/schemas/demo_tabular.yaml"
FIXTURE = Path(os.environ.get("DGEN_ELLIPTIC_FIXTURE",
                              HERE / "tests/fixtures/sample2000.jsonl"))


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    synthetic.make(d / "data")
    synthetic.score(d / "data/train.csv", d / "data", "BASE", d / "scores")
    spec = DataSpec(SCHEMA)
    train, pool = read_rows(d / "data/train.csv"), read_rows(d / "data/pool.csv")
    spec.fit(train + pool)
    p = np.array([float(r["p"]) for r in read_rows(d / "scores/BASE_pool.csv")])
    fails, ok, summ = failures(spec, pool, p, 0.3)
    return {"dir": d, "spec": spec, "train": train, "pool": pool, "fails": fails, "ok": ok, "W": build(spec, fails, ok)}


def _config(tmp, demo, **over):
    d = demo["dir"]
    cfg = {"run_name": "t", "out_dir": str(tmp / "out"), "schema": str(SCHEMA),
           "data": {"train": str(d / "data/train.csv"), "pool": str(d / "data/pool.csv"),
                    "leak_check_rows": [str(d / "data/val.csv"), str(d / "data/test.csv")],
                    "val_rows": str(d / "data/val.csv"), "scores_dir": str(d / "scores"), "model": "BASE"},
           "compare": {"bootstrap": {"reps": 100}}, **over}
    p = tmp / "run.json"
    p.write_text(json.dumps(cfg))
    return p


# ---------------- schema ----------------
def test_rules_hold_on_real_rows(demo):
    s = demo["spec"]
    assert all(s.check(s.feats(r)) == [] for r in demo["train"][:500])


def test_repair_fixes_garbage_and_keeps_real_rows(demo):
    s, rng = demo["spec"], np.random.default_rng(0)
    for _ in range(200):
        assert s.check(s.repair({k: float(rng.normal(0, 50)) for k in s.names()})) == []
    for r in demo["train"][:200]:
        f = s.feats(r)
        assert all(abs(f[k] - v) < 1e-6 for k, v in s.repair(f).items())


# ---------------- recipes ----------------
def test_recipe_unknown_keys_rejected():
    with pytest.raises(RecipeError):
        normalize({"methd": "hard"})
    with pytest.raises(RecipeError):
        normalize({"method": "smote", "params": {"kk": 1}})
    with pytest.raises(RecipeError):
        normalize({"method": "interp"})                                 # only the Stage 1 methods
    with pytest.raises(RecipeError):
        normalize({"method": "external"})                               # needs params.external
    with pytest.raises(RecipeError):
        normalize({"method": "smote", "target": {"types": ["FN0"]}})   # smote is not targeted


def test_recipe_hash_ignores_name_and_note():
    a = {"name": "a", "note": "x", "method": "hard", "n": 10}
    b = {"name": "b", "note": "y", "method": "hard", "n": 10}
    assert spec_hash(a) == spec_hash(b) != spec_hash({**a, "n": 11})


def test_allocation():
    assert sum(generate.allocate(101, {"a": 10, "b": 30, "c": 1}).values()) == 101
    assert generate.allocate(9, {"a": 10, "b": 30, "c": 1}, "uniform") == {"a": 3, "b": 3, "c": 3}


# ---------------- generation ----------------
@pytest.mark.parametrize("method", ["hard", "smote", "borderline"])
def test_every_method_valid_rows_real_seeds_label_kept(demo, method):
    s, fails = demo["spec"], demo["fails"]
    rows, prov, _ = generate.generate(s, method, 60, fails, demo["train"], demo["W"])
    assert rows and len(rows) == len(prov)
    assert all(s.check(s.feats(r)) == [] for r in rows)
    if method in generate.TARGETED:
        lab = {s.id(r): s.y(r) for r in fails}
        assert all(p["seed_id"] in lab and s.y(r) == lab[p["seed_id"]] for r, p in zip(rows, prov))
    else:
        assert all(s.y(r) == 1 for r in rows)


def test_types_target_and_external(demo):
    s, fails, W = demo["spec"], demo["fails"], demo["W"]
    _, prov, _ = generate.generate(s, "hard", 30, fails, demo["train"], W, types=["FN0"])
    assert {p["type"] for p in prov} == {"FN0"}
    ext = [dict(r, _seed_id=s.id(r)) for r in fails[:5]]
    rows, prov, _ = generate.generate(s, "external", 0, fails, external=ext, W=W)
    assert len(rows) == 5 and prov[0]["seed_id"] == s.id(fails[0])
    type_of = {i: t["key"] for t in W["types"] for i in t["member_ids"]}
    assert prov[0]["type"] == type_of.get(s.id(fails[0]))              # type looked up from the seed


def test_external_provenance_file_and_skip(demo):
    """Stage 1 LLM output: rows without _seed_id, seed ids in a separate provenance.jsonl (as run_gen_llm.py writes)."""
    s, fails, W = demo["spec"], demo["fails"], demo["W"]
    ext = [s.make_row(r, s.feats(r), s.y(r), f"syn_M2_{i:05d}") for i, r in enumerate(fails[:40])]
    eprov = [{"id": s.id(x), "seed_id": s.id(r), "judge": 8} for x, r in zip(ext, fails[:40])]
    type_of = {i: t["key"] for t in W["types"] for i in t["member_ids"]}
    rows, prov, st = generate.generate(s, "external", 0, fails, external=ext, provenance=eprov, W=W)
    assert [p["seed_id"] for p in prov] == [s.id(r) for r in fails[:40]] and prov[0]["judge"] == 8
    t0 = type_of[s.id(fails[0])]
    rows, prov, st = generate.generate(s, "external", 0, fails, external=ext, provenance=eprov, W=W, skip_types=(t0,))
    assert t0 not in {p["type"] for p in prov} and st["skipped_by_type"][t0] > 0


# ---------------- quality ----------------
def test_dedup_leak_and_copies(demo):
    s, tr = demo["spec"], demo["train"]
    val = read_rows(demo["dir"] / "data/val.csv")
    syn = [s.make_row(tr[0], s.feats(val[0]), s.y(val[0]), "syn_leak"),
           s.make_row(tr[0], s.feats(tr[1]), s.y(tr[1]), "syn_c1"), s.make_row(tr[0], s.feats(tr[1]), s.y(tr[1]), "syn_c2")]
    kept, _, q, _ = quality.run_checks(s, syn, {}, tr + demo["pool"], val, ["rules", "dedup"], ["dedup"])
    assert q["leak_eval"] == 1 and q["dup_internal"] == 1 and q["synthetic_copy_of_real"] == 2 and kept == []


def test_cllm_catches_flipped_labels():
    rng = np.random.default_rng(1)
    s = DataSpec({"id": "id", "label": "y", "features": {"columns": ["a", "b", "c"]}, "transform": "none",
                  "constraints": {"nonneg": "auto"}})
    real = [{"id": f"r{i}", "a": float(a), "b": float(b), "c": float(c), "y": int(a > 0.5)}
            for i, (a, b, c) in enumerate(rng.random((3000, 3)))]
    s.fit(real)
    clear = [r for r in real if abs(r["a"] - 0.5) > 0.3][:60]
    syn = [s.make_row(r, s.feats(r), 1 - r["y"], f"flip{i}") for i, r in enumerate(clear)] + \
          [s.make_row(r, s.feats(r), r["y"], f"keep{i}") for i, r in enumerate(clear)]
    prov = {s.id(x): {"seed_id": r["id"]} for x, r in zip(syn, clear + clear)}
    kept, _, _, _ = quality.run_checks(s, syn, prov, real, [], ["cllm"], ["cllm"])
    ids = {s.id(r) for r in kept}
    assert sum(i.startswith("flip") for i in ids) <= 6 and sum(i.startswith("keep") for i in ids) >= 54


def test_filter_must_be_a_check(demo):
    with pytest.raises(ValueError):
        quality.run_checks(demo["spec"], [], {}, demo["train"], [], ["rules"], ["cllm"])


def test_regions_disjoint(demo):
    reg = Types(demo["W"]).region(demo["spec"].matrix(read_rows(demo["dir"] / "data/test.csv")))
    assert set(reg) <= set(Types(demo["W"]).keys) | {"other"}


def test_spotcheck_status(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("id,verdict\na,ok\nb,wrong_label\nc,maybe\n")
    st = spotcheck.status(p)
    assert st["filled"] == 2 and not st["done"] and st["invalid"] == ["maybe"]


# ---------------- comparison ----------------
def test_paired_bootstrap_detects_gain_not_noise():
    import pandas as pd
    rng = np.random.default_rng(0)
    y = (rng.random(3000) < 0.1).astype(int)
    df = lambda p: pd.DataFrame({"id": [f"i{i}" for i in range(3000)], "y": y, "p": np.clip(p, 0, 1)})  # noqa: E731
    base = 0.1 + 0.3 * y + rng.normal(0, 0.25, 3000)
    res = compare({"A": df(base), "B": df(0.1 + 0.6 * y + rng.normal(0, 0.25, 3000)), "C": df(base + rng.normal(0, 0.01, 3000))},
                  "A", {"A": 0.5, "B": 0.5, "C": 0.5}, reps=200)
    d = {(x["run"], x["metric"]): x for x in res["diffs"]}
    assert d[("B", "auprc")]["significant_better"] and not d[("C", "auprc")]["significant_better"]


def test_test_split_locked(demo):
    with pytest.raises(SplitLocked):
        load_scores(demo["dir"] / "scores", "BASE", "test")


# ---------------- CLI end to end ----------------
def test_cli_end_to_end(tmp_path, demo):
    cfg = _config(tmp_path, demo)
    out = tmp_path / "out"
    assert main(["check", str(cfg)]) == 0
    assert main(["diagnose", str(cfg)]) == 0
    with pytest.raises(FileExistsError):
        main(["diagnose", str(cfg)])                         # diagnosed once per run
    assert (out / "diagnosis/diagnosis.md").exists()
    (out / "recipes/a.json").write_text(json.dumps({"method": "borderline", "n": 150, "note": "t"}))
    (out / "recipes/b.json").write_text(json.dumps({"method": "hard", "n": 150, "note": "t"}))
    (out / "recipes/c.json").write_text(json.dumps({"method": "borderline", "n": 150, "name": "dup"}))
    (out / "recipes/bad.json").write_text(json.dumps({"method": "nope"}))
    assert main(["generate", str(cfg)]) == 0
    recs = [json.loads(l) for l in (out / "archive.jsonl").read_text().splitlines()]
    gen = [r for r in recs if r["source"] == "recipe"]
    assert len(gen) == 2                                     # c = same content as a, bad = invalid
    h = next(r["hash"] for r in gen if r["spec"]["method"] == "borderline")
    for f in ["synthetic.jsonl", "verified.jsonl", "flags.jsonl", "spotcheck.csv", "quality_report.md"]:
        assert (out / "arms" / h / f).exists()
    assert main(["build", str(cfg), h, "--name", "m1"]) == 0
    rep = json.loads((out / "train/m1/build_report.json").read_text())
    assert rep["ok"] and rep["rows"] == rep["base"] + rep["added"] and rep["base"] == len(demo["train"])
    synthetic.score(out / "train/m1/train.csv", demo["dir"] / "data", "M1", demo["dir"] / "scores")
    assert main(["compare", str(cfg), "--runs", f"base=BASE,{h}=M1", "--baseline", "base", "--tag", "v1"]) == 0
    with pytest.raises(FileExistsError):
        main(["compare", str(cfg), "--runs", f"base=BASE,{h}=M1", "--baseline", "base", "--tag", "v1"])
    with pytest.raises(SystemExit):
        main(["final-test", str(cfg), "--runs", f"base=BASE,{h}=M1", "--baseline", "base", "--tag", "t1"])   # needs --allow-test
    assert main(["final-test", str(cfg), "--allow-test", "--runs", f"base=BASE,{h}=M1", "--baseline", "base", "--tag", "t1"]) == 0
    with pytest.raises(RuntimeError):
        main(["final-test", str(cfg), "--allow-test", "--runs", f"base=BASE,{h}=M1", "--baseline", "base", "--tag", "t2"])
    assert main(["record", str(cfg), h]) == 0
    with pytest.raises(FileExistsError):
        main(["record", str(cfg), h])                        # records are never overwritten
    assert main(["report", str(cfg)]) == 0
    qr = (out / "arms" / h / "quality_report.md").read_text()
    assert "A/B" in qr and "待人工抽检" in qr
    kinds = [r["source"] for r in (json.loads(l) for l in (out / "archive.jsonl").read_text().splitlines())]
    assert kinds.count("diagnosis") == 1 and kinds.count("compare") == 1 and kinds.count("final_test") == 1


def test_skip_hard_share(tmp_path, demo):
    cfg = _config(tmp_path, demo)
    main(["diagnose", str(cfg)])
    from dgen.run import Run
    run = Run(cfg)
    hard = {k: v["hard"] for k, v in run.learn()["by_type"].items() if k.startswith("FN")}
    lim = sorted(hard.values())[0] + 1e-9
    if all(v > lim for v in hard.values()):
        pytest.skip("no FN type below the limit")
    rec = run.generate({"method": "hard", "n": 40, "target": {"kinds": ["FN"], "skip_hard_share": lim}}, log=lambda *_: None)
    assert set(rec["stats"]["skipped_types_hard_share"]) == {k for k, v in hard.items() if v > lim}
    with pytest.raises(ValueError):
        run.generate({"method": "hard", "n": 40, "target": {"kinds": ["FN"], "skip_hard_share": -1}}, log=lambda *_: None)


# ---------------- Elliptic++ schema on real rows ----------------
@pytest.mark.skipif(not FIXTURE.exists(), reason="Elliptic fixture not available (set DGEN_ELLIPTIC_FIXTURE)")
def test_elliptic_schema_on_real_rows(tmp_path):
    rows = read_rows(FIXTURE)
    s = DataSpec(HERE / "configs/schemas/elliptic_addr.yaml", rows)
    assert all(s.check(s.feats(r)) == [] for r in rows)
    fails = [dict(r, _diag={"p": 0.1, "kind": "FN" if r["meta"]["y"] == 1 else "FP", "thr": 0.5}) for r in rows[:200]]
    W = build(s, fails, rows[200:600])
    for m in ["hard", "smote", "borderline"]:
        out, _, _ = generate.generate(s, m, 50, fails, rows[600:], W)
        assert out and all(s.check(s.feats(r)) == [] for r in out), m
        r = out[0]
        assert set(r) == set(rows[0]) and set(r["state"]["features"]) == set(rows[0]["state"]["features"])
        assert r["target"] == ({"yes": 1.0, "no": 0.0} if r["meta"]["y"] == 1 else {"yes": 0.0, "no": 1.0})
