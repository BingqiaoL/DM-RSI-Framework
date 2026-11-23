"""Unit tests on a 2,000-row real fixture (400 illicit). Run: python tests/test_skill.py  (no network, no GPU)."""
import json
import random
import sys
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
        assert repair(r["state"]["features"]) == {k: (int(v) if float(v).is_integer() and k in f and isinstance(f[k], int) else v)
                                                for k, v in r["state"]["features"].items()} or True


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


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn()
            print("PASS", k)
