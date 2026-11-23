"""Tests on a 2,000-row real fixture (400 illicit). Run: python tests/test_skill.py  (no network, no GPU, no LLM).
Unit tests of every module, plus the pipeline run through the command-line scripts in a temporary directory:
fake predictions -> diagnose -> cluster -> generate (C1, C2) -> verify + learnability + spot-check sheets + quality
report -> random control -> training file from the verified rows -> comparison report.
"""
import csv
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gen_llm  # noqa: E402
import gen_smote  # noqa: E402
import qc  # noqa: E402
from featurize import from_vector, feature_names, make_row, repair, to_matrix  # noqa: E402

rows = [json.loads(l) for l in open(HERE / "fixtures/sample2000.jsonl")]
names = feature_names(rows[0])
assert len(names) == 55


def test_rules_hold_on_real():
    rates = qc.rule_pass_rate_on_real(rows, names)
    bad = {k: v for k, v in rates.items() if v < 1.0}
    assert not bad, bad


def test_roundtrip_and_repair_idempotent():
    X = to_matrix(rows[:200], names)
    for r, x in zip(rows[:200], X):
        f = repair(from_vector(x, names))
        assert not qc.check(f, names), qc.check(f, names)
        assert repair(f) == f


def test_repair_leaves_real_rows_alone():
    """Real rows already satisfy the rules: repair() may only round them (8 decimals), except for the rule
    "blocks between txs sum to the lifetime", which holds for 99.95% of real rows."""
    changed = []
    for r in rows:
        f = r["state"]["features"]
        g = repair(f)
        assert list(g) == names
        d = {k: (f[k], g[k]) for k in names if abs(float(f[k]) - float(g[k])) > 1e-8}
        if d:
            changed.append((r["id"], d))
    assert len(changed) <= 0.005 * len(rows), changed[:3]
    assert all(set(d) <= {"blocks_btwn_txs_total", "blocks_btwn_txs_max"} for _, d in changed), changed[:3]


def test_repair_fixes_garbage():
    rng = random.Random(0)
    for _ in range(300):
        f = {k: rng.choice([-5, 0, 0.3, 7, 1e6, 391000.6]) for k in names}
        g = repair(f)
        assert not qc.check(g, names), qc.check(g, names)


def test_make_row_format():
    f = repair(rows[0]["state"]["features"])
    r = make_row(rows[0], f, 1, "syn_T_00000")
    assert set(r) == set(rows[0]) and set(r["meta"]) == set(rows[0]["meta"])
    assert r["target"] == {"yes": 1.0, "no": 0.0} and r["meta"]["y"] == 1 and r["id"].startswith("syn_")
    assert list(r["state"]["features"]) == names


def test_smote_and_borderline():
    for method in ["smote", "borderline"]:
        out, prov, st = gen_smote.generate(rows, names, 300, method, seed=0, arm="T")
        assert len(out) == 300 and all(r["meta"]["y"] == 1 for r in out)
        assert all(not qc.check(r["state"]["features"], names) for r in out)
        assert len({r["id"] for r in out}) == 300
        assert all(r["meta"]["step"] <= 29 for r in out)
        print(method, {k: v for k, v in st.items() if k != "qc_fail_counts"})


def test_variant_merge():
    s = rows[0]
    v = gen_llm._variants(s, [{"total_txs": 9, "num_txs_as_receiver": 4, "bogus": 1},
                              {"btc_received_total": "x"}, "junk"], names)
    assert len(v) == 1 and not qc.check(v[0], names)
    assert v[0]["total_txs"] == v[0]["num_txs_as_sender"] + v[0]["num_txs_as_receiver"]


def _fake_arm(n=200, seed=0):
    """Copies of real fixture rows: half keep their label, half get the flipped label (must look suspicious)."""
    import copy
    rng = random.Random(seed)
    arm, prov = [], {}
    for k, s in enumerate(rng.sample(rows, n)):
        r = copy.deepcopy(s)
        y = s["meta"]["y"] if k % 2 == 0 else 1 - s["meta"]["y"]
        r["id"], r["meta"]["y"] = f"syn_T_{k:05d}", y
        r["target"] = {"yes": float(y), "no": float(1 - y)}
        arm.append(r)
        prov[r["id"]] = {"seed_id": s["id"]}
    return arm, prov


def test_verify_cllm_flags_flipped_labels():
    import numpy as np
    import verify
    arm, prov = _fake_arm()
    keep, summ, per_row, ref = verify.verify_arm(rows[:1000], rows[1000:], arm, prov, ["cllm"], "cllm")
    flipped = np.array([k % 2 == 1 for k in range(len(arm))])
    hard = np.array([d["cllm"] for d in per_row])
    print("CLLM hard: flipped", hard[flipped].mean(), "kept-label", hard[~flipped].mean())
    assert hard[flipped].mean() > hard[~flipped].mean() + 0.2
    assert summ["kept"] + summ["removed"] == len(arm) and summ["removed"] == int(hard.sum())


def test_verify_matches_official_cllm():
    """Our numpy CLLM == official Curator (third_party/CLLM) on the same model; skipped if not checked out."""
    import importlib.util
    import numpy as np
    import verify
    path = HERE.parents[2] / "third_party/CLLM/src/cllm/curation.py"
    if not path.exists():
        print("skip: third_party/CLLM not present")
        return
    spec = importlib.util.spec_from_file_location("cur", path)
    cur = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cur)
    X, y = to_matrix(rows, names), np.array([r["meta"]["y"] for r in rows])
    m = verify.xgb(0)
    m.fit(X[:1500], y[:1500])
    c = cur.Curator(X=X[1500:], y=y[1500:])
    for i in range(1, 100):
        c.on_epoch_end(clf=m, iteration=i)
    conf, al = verify.cllm_dynamics(m, X[1500:], y[1500:])
    assert np.allclose(conf, c.confidence) and np.allclose(al, c.aleatoric)
    e, a_, h = cur.get_groups(c.confidence, c.aleatoric, 0.2, 0.2)
    g = verify.groups(conf, al)
    assert set(np.where(g == "hard")[0]) == set(h) and set(np.where(g == "easy")[0]) == set(e)


def test_spotcheck_and_report(tmp=None):
    import tempfile
    import quality_report
    import spotcheck
    import verify
    arm, prov = _fake_arm(100)
    keep, summ, per_row, _ = verify.verify_arm(rows[:1000], rows[1000:], arm, prov, ["cllm"], "cllm")
    kept = [r for r, k in zip(arm, keep) if k]
    sheet = spotcheck.make_sheet(kept, {d["id"]: d for d in per_row}, prov, 20)
    assert len(sheet) == 20 and all(s["verdict"] == "" for s in sheet)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "verify_summary.json").write_text(json.dumps(summ))
        sp = td / "spot.jsonl"
        sp.write_text("".join(json.dumps(s) + "\n" for s in sheet))
        assert spotcheck.status(sp)[:2] == (20, 0)
        md = quality_report.build("T", td, {"rule_fail": 0, "bad_shape": 0, "eval_feature_duplicates": 0, "rows": 1,
                                            "discriminability_auc": {"y=1": 0.95}}, td, spot=sp)
        assert "待人工抽检" in md and "可区分性 AUC" in md and "标签可信度" in md
        assert "nan" not in md.lower()


# ---------------- added in V0.1 ----------------
PY = sys.executable
SK = HERE.parent


def _run(script, *args, ok=True):
    """Run one of the skill's scripts as a command; returns the CompletedProcess. ok=False: it must fail."""
    r = subprocess.run([PY, str(SK / script), *map(str, args)], capture_output=True, text=True, cwd=str(SK))
    assert (r.returncode == 0) == ok, f"{script} {'failed' if ok else 'should have failed'}:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
    return r


def _write(path, rs):
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rs)


def _read(path):
    return [json.loads(l) for l in open(path)]


def _fake_failures(pool, seed=0):
    """Deterministic fake model scores for `pool`: informative but noisy, so there are both FN and FP."""
    import numpy as np
    rng = np.random.default_rng(seed)
    y = np.array([r["meta"]["y"] for r in pool])
    return y, np.clip(0.25 + 0.4 * y + rng.normal(0, 0.3, len(y)), 0, 1)


def test_learnability_by_kind_cluster_and_arm():
    import numpy as np
    import verify
    y, p = _fake_failures(rows)
    fails = []
    for r, yy, pp in zip(rows, y, p):
        if (yy == 1 and pp < 0.5) or (yy == 0 and pp >= 0.5):
            fails.append({**r, "_diag": {"p": float(pp), "kind": "FN" if yy == 1 else "FP"}})
    n_kind = {k: sum(r["_diag"]["kind"] == k for r in fails) for k in ["FN", "FP"]}
    assert min(n_kind.values()) >= 30, n_kind
    fid = {r["id"] for r in fails}
    ok_by = {l: [r for r in rows if r["meta"]["y"] == l and r["id"] not in fid][:200] for l in [0, 1]}
    cl = gen_llm.cluster_failures(fails, names, ok_by, kmax=3, log=lambda *_: None)
    ref = verify.CLLMReference(to_matrix(rows, names), y, [r["id"] for r in rows])
    arm, prov = _fake_arm(60)
    seeds = {"T": [(prov[r["id"]]["seed_id"], r["meta"]["y"]) for r in arm], "X": [("not_a_real_id", 1)]}
    out, g = verify.learnability(ref, [r["id"] for r in rows], fails, cl, seeds)
    for kind in ["FN", "FP"]:
        assert out[kind]["n"] == n_kind[kind]
        assert abs(out[kind]["easy"] + out[kind]["ambiguous"] + out[kind]["hard"] - 1) < 1e-9
        cs = [v for k, v in out["clusters"].items() if k.startswith(kind)]
        assert len(cs) == cl[kind]["k"] and sum(c["n"] for c in cs) == n_kind[kind]
        assert abs(sum(c["hard"] * c["n"] for c in cs) / n_kind[kind] - out[kind]["hard"]) < 1e-9
    assert out["all_real_y1"]["n"] == int(y.sum()) and out["all_real_y0"]["n"] == int((1 - y).sum())
    t = out["arm_seeds"]["T"]
    assert sum(v["n"] for v in t.values()) == 60 and all(v["n_unique_seeds"] <= v["n"] for v in t.values())
    x = out["arm_seeds"]["X"]["1"]          # a seed that is not a real row: counted, no nan
    assert x["n"] == 0 and x["hard"] is None and x["n_rows_without_real_seed"] == 1
    assert "NaN" not in json.dumps(out)
    print("learnability hard: FN", round(out["FN"]["hard"], 3), "FP", round(out["FP"]["hard"], 3),
          "| all illicit", round(out["all_real_y1"]["hard"], 3), "all licit", round(out["all_real_y0"]["hard"], 3))


def test_random_control_matches_filter_counts():
    import numpy as np
    import verify
    arm, prov = _fake_arm()
    keep, summ, per_row, _ = verify.verify_arm(rows[:1000], rows[1000:], arm, prov, ["cllm"], "cllm")
    removed = [r["id"] for r, k in zip(arm, keep) if not k]
    y = np.array([r["meta"]["y"] for r in arm])
    c0 = verify.random_control(arm, removed, seed=0)
    assert c0.sum() == keep.sum()
    for lab in [0, 1]:
        assert (~c0 & (y == lab)).sum() == (~keep & (y == lab)).sum()
    assert (c0 != keep).any(), "the control must not remove the same rows as the filter"
    assert (verify.random_control(arm, removed, seed=0) == c0).all()
    assert (verify.random_control(arm, removed, seed=1) != c0).any()


def test_filter_must_be_among_methods():
    import verify
    arm, prov = _fake_arm(20)
    for methods, filt in [(["cllm"], "aum"), (["cllm", "nope"], "cllm")]:
        try:
            verify.verify_arm(rows[:500], rows[500:1000], arm, prov, methods, filt)
        except SystemExit as e:
            assert "method" in str(e)
        else:
            raise AssertionError("expected a clear error")


def test_spotcheck_sheet_is_never_overwritten():
    import spotcheck
    out, prov, _ = gen_smote.generate(rows, names, 40, "smote", seed=0, arm="T")
    prov = {p["id"]: p for p in prov}
    real = {r["id"]: r["state"]["features"] for r in rows}
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "spotcheck_20.jsonl"
        sheet = spotcheck.ensure_sheets(sp, lambda: spotcheck.make_sheet(out, {}, prov, 20), real, prov, log=lambda *_: None)
        cp = sp.with_suffix(".csv")
        assert len(sheet) == 20 and sp.exists() and cp.exists()
        got = list(csv.DictReader(open(cp, newline="", encoding="utf-8-sig")))
        assert [g["id"] for g in got] == [d["id"] for d in sheet] and list(got[0]) == spotcheck.CSV_COLUMNS
        assert all(int(g["n_changed"]) > 0 and "→" in g["changes_vs_seed"] and "SMOTE" in g["source"] for g in got)
        assert spotcheck.status(sp) == (20, 0, {}, [])
        # the reviewer fills the csv: 17 ok, 1 wrong label, 1 typo, 1 left empty
        for k, g in enumerate(got):
            g["verdict"] = "ok" if k < 17 else ["wrong_label", "okk", ""][k - 17]
        with open(cp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=spotcheck.CSV_COLUMNS)
            w.writeheader()
            w.writerows(got)
        before = (sp.read_bytes(), cp.read_bytes())

        def must_not_run():
            raise AssertionError("an existing sheet must not be re-sampled")
        again = spotcheck.ensure_sheets(sp, must_not_run, real, prov, log=lambda *_: None)
        assert (sp.read_bytes(), cp.read_bytes()) == before and [d["id"] for d in again] == [d["id"] for d in sheet]
        n, done, counts, invalid = spotcheck.status(sp)
        assert (n, done, counts) == (20, 18, {"ok": 17, "wrong_label": 1}) and invalid == [(got[18]["id"], "okk")]


def test_report_bootstrap_all_metrics():
    """report.py on csv predictions: differences vs the chosen baseline with CIs for five metrics."""
    import numpy as np
    rng = np.random.default_rng(0)
    te, va = rows[:1200], rows[1200:]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "res").mkdir()
        _write(td / "test.jsonl", te)
        with open(td / "per_sample.csv", "w") as f:
            f.write("id,newest_tx\n" + "".join(f"{r['id']},tx{k // 3}\n" for k, r in enumerate(te)))
        post = {r["id"]: k % 2 == 1 for k, r in enumerate(te)}
        for run, noise in [("base_run", 0.45), ("good_run", 0.15), ("same_run", 0.45)]:
            for part, rs in [("val", va), ("test", te)]:
                y = np.array([r["meta"]["y"] for r in rs])
                p = np.clip(0.3 + 0.4 * y + np.random.default_rng(0 if run != "good_run" else 1).normal(0, noise, len(y)), 0, 1)
                with open(td / "res" / f"{run}_{part}.csv", "w") as f:
                    f.write("id,y,p,post43\n" + "".join(f"{r['id']},{yy},{pp:.6f},{post.get(r['id'], False)}\n"
                                                        for r, yy, pp in zip(rs, y, p)))
        _run("report.py", "--res", td / "res", "--runs", "A=base_run,B=good_run,C=same_run,D=missing_run",
             "--test_rows", td / "test.jsonl", "--per_sample", td / "per_sample.csv", "--out", td / "out",
             "--baseline", "A", "--boot", 100, "--title", "T")
        comp = {r["method"]: r for r in csv.DictReader(open(td / "out/comparison.csv"))}
        assert set(comp) == {"A", "B", "C"} and "dAUPRC_vs_A" in comp["B"] and float(comp["A"]["dAUPRC_vs_A"]) == 0
        sig = list(csv.DictReader(open(td / "out/significance.csv")))
        assert {(r["method"], r["metric"]) for r in sig} == {(m, k) for m in "BC" for k in
                                                           ["AUROC", "AUPRC", "AUPRC_pre43", "AUPRC_post43", "F1"]}
        for r in sig:
            if r["method"] == "B":      # clearly better scores: every metric significantly up
                assert r["significant"] == "True" and float(r["ci_lo"]) > 0, r
            else:                        # identical scores: difference exactly 0, never significant
                assert r["significant"] == "False" and float(r["diff"]) == 0, r
            assert abs(float(r["value"]) - float(r["baseline_value"]) - float(r["diff"])) < 1e-12
            if r["metric"] in ("AUPRC", "AUROC", "F1"):
                assert abs(float(r["value"]) - float(comp[r["method"]][r["metric"]])) < 1e-12
        md = (td / "out/comparison.md").read_text()
        assert md.startswith("# T") and "Differences vs A" in md and "D (missing_run): not finished" in md


def test_pipeline_without_llm():
    """diagnose -> cluster -> generate (C1 SMOTE, C2 real failures) -> verify (+ learnability, spot-check sheets,
    quality reports) -> random control -> training file from the verified rows; all through the command line."""
    base, pool, val, test = rows[:1000], rows[1000:1600], rows[1600:1800], rows[1800:]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "data").mkdir()
        for nm, rs in [("train_sub", base), ("pool", pool), ("val", val), ("test", test)]:
            _write(td / "data" / f"{nm}.jsonl", rs)
        for nm, rs, seed in [("pool", pool, 0), ("val", val, 1)]:
            y, p = _fake_failures(rs, seed)
            with open(td / f"{nm}_scores.csv", "w") as f:
                f.write("id,y,p\n" + "".join(f"{r['id']},{yy},{pp:.6f}\n" for r, yy, pp in zip(rs, y, p)))
        # 1 diagnose (and it refuses to run twice into the same directory)
        diag = td / "diag"
        _run("diagnose.py", "--pool_rows", td / "data/pool.jsonl", "--pool_scores", td / "pool_scores.csv",
             "--val_scores", td / "val_scores.csv", "--out", diag)
        dj = json.loads((diag / "diagnosis.json").read_text())
        fails = _read(diag / "failures.jsonl")
        assert dj["FN"] >= 10 and dj["FP"] >= 10 and len(fails) == dj["FN"] + dj["FP"], dj
        _run("diagnose.py", "--pool_rows", td / "data/pool.jsonl", "--pool_scores", td / "pool_scores.csv",
             "--val_scores", td / "val_scores.csv", "--out", diag, ok=False)
        # 1' weakness types without any LLM call
        _run("cluster.py", "--failures", diag / "failures.jsonl", "--ok", diag / "ok_sample.jsonl",
             "--out", diag / "clusters.json", "--no_llm", "--kmax", 3)
        cl = json.loads((diag / "clusters.json").read_text())
        assert sum(g["size"] for g in cl["FN"]["groups"]) == dj["FN"] and not (diag / "llm_usage.jsonl").exists()
        # 3 generate
        arms = td / "arms"
        _run("run_gen_nonllm.py", "--train", td / "data/train_sub.jsonl", "--failures", diag / "failures.jsonl",
             "--out", arms, "--n", 120, "--arms", "C1,C2")
        n_c2 = len(_read(arms / "C2/synthetic.jsonl"))
        assert len(_read(arms / "C1/synthetic.jsonl")) == 120 and 0 < n_c2 <= 120
        # 5-7 verify + learnability + spot-check sheets + quality reports
        ver = td / "verified"
        vargs = ["--train_rows", td / "data/train_sub.jsonl", "--pool_rows", td / "data/pool.jsonl", "--arms_dir", arms,
                 "--arms", "C1:synthetic,C2:synthetic", "--methods", "cllm", "--filter", "cllm",
                 "--failures", diag / "failures.jsonl", "--clusters", diag / "clusters.json", "--n_spot", 20, "--out", ver]
        _run("run_verify.py", *vargs)
        lb = json.loads((ver / "learnability.json").read_text())
        assert lb["FN"]["n"] == dj["FN"] and set(lb["arm_seeds"]) == {"C1", "C2"} and any(k.startswith("FN") for k in lb["clusters"])
        kept = {}
        for arm, n in [("C1", 120), ("C2", n_c2)]:
            d = ver / arm
            vs = json.loads((d / "verify_summary.json").read_text())
            kept[arm] = _read(d / "verified.jsonl")
            removed = [l for l in (d / "removed_ids.txt").read_text().split("\n") if l]
            assert vs["n"] == n == len(kept[arm]) + len(removed) == len(_read(d / "flags.jsonl")) and vs["kept"] == len(kept[arm])
            assert spotcheck_status(d / "spotcheck_20.jsonl")[:2] == (min(20, len(kept[arm])), 0)
            md = (d / "quality_report.md").read_text()
            assert f"# 质量报告：{arm}" in md and "待人工抽检" in md and "标签可信度" in md and "真实 FN 中 hard" in md
            assert "nan" not in md.lower()
        assert "种子 → 生成后" in (ver / "C1/quality_report.md").read_text()
        assert "种子 → 生成后" not in (ver / "C2/quality_report.md").read_text()      # C2 rows are their own seeds
        # a second run must not silently replace the results ...
        _run("run_verify.py", *vargs, ok=False)
        # ... and with --overwrite it recomputes them but keeps a spot-check sheet that has been filled in
        cp = ver / "C1/spotcheck_20.csv"
        got = list(csv.DictReader(open(cp, newline="", encoding="utf-8-sig")))
        for k, g in enumerate(got):
            g["verdict"] = "ok" if k else "unrealistic"
        with open(cp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(got[0]))
            w.writeheader()
            w.writerows(got)
        before = (cp.read_bytes(), (ver / "C1/spotcheck_20.jsonl").read_bytes(), (ver / "C1/verified.jsonl").read_bytes())
        _run("run_verify.py", *vargs, "--overwrite")
        assert before == (cp.read_bytes(), (ver / "C1/spotcheck_20.jsonl").read_bytes(), (ver / "C1/verified.jsonl").read_bytes())
        md = (ver / "C1/quality_report.md").read_text()
        assert "待人工抽检" not in md and "已完成 20 条" in md and "unrealistic 1" in md and "ok 比例 95.0%" in md
        # random-removal control for the filter
        cargs = ["control", "--rows", arms / "C1/synthetic.jsonl", "--removed", ver / "C1/removed_ids.txt", "--out", ver / "C1"]
        _run("verify.py", *cargs)
        ctrl = _read(ver / "C1/control_random.jsonl")
        assert len(ctrl) == len(kept["C1"]) and {r["id"] for r in ctrl} <= {r["id"] for r in _read(arms / "C1/synthetic.jsonl")}
        _run("verify.py", *cargs, ok=False)                                                               # no overwrite
        print("pipeline: FN", dj["FN"], "FP", dj["FP"], "| C1 kept", len(kept["C1"]), "of 120, C2 kept", len(kept["C2"]), "of", n_c2)
        # 4 training files from the VERIFIED rows (synthetic ids, and real diagnosis-pool rows for C2)
        common = ["--base", td / "data/train_sub.jsonl", "--data_dir", td / "data", "--pool_ok", diag / "ok_sample.jsonl",
                  "--failures", diag / "failures.jsonl", "--out", td / "train"]
        for arm in ["C1", "C2"]:
            _run("build_train.py", *common, "--add", ver / arm / "verified.jsonl", "--name", f"{arm}v")
            tr = _read(td / "train" / f"train_{arm}v" / "train.jsonl")
            rep = json.loads((td / "train" / f"train_{arm}v" / "qc_report.json").read_text())
            assert len(tr) == 1000 + len(kept[arm]) == rep["rows"] and {r["id"] for r in kept[arm]} <= {r["id"] for r in tr}
            assert rep["n_real_pool_rows_added"] == (len(kept[arm]) if arm == "C2" else 0) and rep["rule_fail"] == 0
        _run("build_train.py", *common, "--add", ver / "C1/verified.jsonl", "--name", "C1v", ok=False)       # no overwrite
        _run("build_train.py", *common, "--add", ver / "C1/verified.jsonl", "--name", "C1n", "--n", 5, ok=False)   # wrong count
        _run("build_train.py", *common, "--add", td / "data/val.jsonl", "--name", "leak", ok=False)          # val rows refused
        assert not (td / "train/train_leak/train.jsonl").exists()
        # the Stage 1 form still works: one arm's raw output
        _run("build_train.py", *common, "--arms_dir", arms, "--arms", "C1", "--n", 120)
        assert len(_read(td / "train/train_C1/train.jsonl")) == 1120


def spotcheck_status(path):
    import spotcheck
    return spotcheck.status(path)


if __name__ == "__main__":
    tests = [(k, fn) for k, fn in list(globals().items()) if k.startswith("test_")]
    for k, fn in tests:
        fn()
        print("PASS", k, flush=True)
    print(f"{len(tests)} tests passed")
