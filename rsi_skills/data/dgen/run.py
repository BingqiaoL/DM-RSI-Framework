"""One Data Generation RSI run: config, inputs, output directory and the append-only archive.

Output directory (``out_dir`` of the run config):
  diagnosis/   failures.jsonl, ok_sample.jsonl, weakness.json, learnability.json, diagnosis.json, diagnosis.md
  recipes/     recipe YAML files written by the agent (each with a `note:`)
  arms/<hash>/ recipe.json, synthetic.jsonl, provenance.jsonl, stats.json, flags.jsonl, verified.jsonl,
               removed_ids.txt, quality_summary.json, spotcheck.csv, quality_report.md
  train/<name>/ train.<fmt>, build_report.json            (dgen build)
  compare/<tag>/ compare.json, compare.md                  (dgen compare, val)
  final_test/<tag>/ ... and final_test.json                (dgen final-test, test, once)
  records/     RSI Learning Records                        (dgen record)
  archive.jsonl  one line per diagnosis / recipe / comparison; never edited by hand
  report.md      rewritten from the archive
"""
from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np

from dgen import build as build_mod
from dgen import compare as cmp
from dgen import diagnose as dg
from dgen import generate as gen
from dgen import quality, report, spotcheck, weakness
from dgen.data import best_threshold, load_scores, read_scores
from dgen.recipe import RecipeError, normalize, spec_hash
from dgen.schema import DataSpec, load_mapping, read_rows, rule_pass_rates, write_rows

QUALITY_DEFAULT = {"checks": ["rules", "dedup", "distance", "discriminability", "cllm"],
                   "filter": ["rules", "dedup", "cllm"], "cllm_threshold": 0.2}


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(_jsonable(obj), indent=1, ensure_ascii=False))


class Run:
    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.cfg = load_mapping(self.config_path)
        b = self.config_path.parent
        self._p = lambda x: None if x is None else (b / Path(str(x)).expanduser()).resolve()
        self.schema_path = self._p(self.cfg["schema"])
        self.spec = DataSpec(self.schema_path)
        d = self.cfg["data"]
        self.d = d
        self.scores_dir = self._p(d["scores_dir"])
        self.splits = {k: d.get(f"{k}_split", k) for k in ("pool", "val", "test")}
        self.out = self._p(self.cfg.get("out_dir", f"runs/{self.cfg['run_name']}"))
        self.qcfg = {**QUALITY_DEFAULT, **self.cfg.get("quality", {})}
        self.dcfg = {"threshold": "max_f1", "kmax": 6, "min_sil": 0.1, "n_ok": 2000, "seed": 0, **self.cfg.get("diagnosis", {})}
        self.ccfg = {"primary": "auprc", "metrics": ["auprc", "auroc", "f1", "brier"],
                     "bootstrap": {"reps": 1000, "seed": 20261121, "level": 0.95}, "accept": {"min_lo": 0.0},
                     **self.cfg.get("compare", {})}
        self.scfg = {"n": 50, "pass_ok_rate": 0.9, **self.cfg.get("spotcheck", {})}
        self.archive_path = self.out / "archive.jsonl"
        self._cache = {}

    # ---------------- inputs ----------------
    def rows(self, key):
        if key not in self._cache:
            v = self.d.get(key)
            paths = v if isinstance(v, list) else ([v] if v else [])
            rows = []
            for p in paths:
                rows += read_rows(self._p(p), self.spec.fmt)
            self._cache[key] = rows
        return self._cache[key]

    def fitted(self):
        if not self.spec.fitted:
            self.spec.fit(self.rows("train") + self.rows("pool"))
        return self.spec

    def pool_scores(self):
        if self.d.get("pool_scores"):
            return read_scores(self._p(self.d["pool_scores"]))
        return load_scores(self.scores_dir, self.d["model"], self.splits["pool"], test_split=self.splits["test"])

    def check(self) -> dict:
        """Facts and problems of the inputs; writes nothing."""
        spec = self.fitted()
        tr, po = self.rows("train"), self.rows("pool")
        out = {"schema": str(self.schema_path), "train": {"rows": len(tr), "pos": sum(spec.y(r) for r in tr)},
               "pool": {"rows": len(po), "pos": sum(spec.y(r) for r in po)},
               "rules_on_real": rule_pass_rates(spec, tr + po),
               "warnings": [], "errors": []}
        tri, poi = {spec.id(r) for r in tr}, {spec.id(r) for r in po}
        if tri & poi:
            out["errors"].append(f"{len(tri & poi)} pool ids are also training ids: the pool must be rows the model did not train on")
        if out["rules_on_real"]["below_100"] or out["rules_on_real"]["adapter_violating_rows"]:
            out["errors"].append("some schema rules fail on real rows: fix the schema before generating")
        try:
            ps = self.pool_scores()
            miss = len(poi - set(ps["id"]))
            out["pool_scores"] = {"rows": len(ps), "missing_pool_ids": miss}
            if miss:
                out["errors"].append(f"{miss} pool rows have no score")
        except Exception as e:  # noqa: BLE001
            out["errors"].append(f"pool scores: {e}")
        try:
            vs = load_scores(self.scores_dir, self.d["model"], self.splits["val"], test_split=self.splits["test"])
            out["val_scores"] = {"rows": len(vs), "pos": int(vs.y.sum()), "has_step": "step" in vs.columns}
        except Exception as e:  # noqa: BLE001
            if self.dcfg["threshold"] == "max_f1":
                out["errors"].append(f"val scores (needed for threshold max_f1): {e}")
        if not self.d.get("leak_check_rows"):
            out["warnings"].append("data.leak_check_rows not set: generated rows are not checked against val/test")
        return out

    # ---------------- archive ----------------
    def archive(self) -> list[dict]:
        if not self.archive_path.exists():
            return []
        return [json.loads(l) for l in self.archive_path.read_text().splitlines() if l.strip()]

    def _append(self, rec):
        self.out.mkdir(parents=True, exist_ok=True)
        with open(self.archive_path, "a") as f:
            f.write(json.dumps(_jsonable(rec), ensure_ascii=False) + "\n")

    # ---------------- diagnosis ----------------
    @property
    def D(self):
        return self.out / "diagnosis"

    def diagnose(self) -> dict:
        if (self.D / "diagnosis.json").exists():
            raise FileExistsError(f"{self.D}/diagnosis.json exists: this run is already diagnosed (start a new run_name)")
        spec, pool = self.fitted(), self.rows("pool")
        ps = self.pool_scores().set_index("id")
        p = ps.loc[[spec.id(r) for r in pool], "p"].values.astype(float)
        if (ps.loc[[spec.id(r) for r in pool], "y"].values != np.array([spec.y(r) for r in pool])).any():
            raise ValueError("labels in the pool score file differ from the pool rows")
        t = self.dcfg["threshold"]
        if t == "max_f1":
            vs = load_scores(self.scores_dir, self.d["model"], self.splits["val"], test_split=self.splits["test"])
            thr = best_threshold(vs.y.values.astype(int), vs.p.values.astype(float))
        else:
            thr = float(t)
        fails, ok, summ = dg.failures(spec, pool, p, thr, self.dcfg["n_ok"], self.dcfg["seed"])
        W = weakness.build(spec, fails, ok, self.dcfg["kmax"], self.dcfg["seed"], min_sil=self.dcfg["min_sil"])
        learn, self._ref = quality.learnability(spec, self.rows("train") + pool, fails, W, th=self.qcfg["cllm_threshold"])
        F = dg.findings(summ, W, learn)
        write_rows(self.D / "failures.jsonl", fails, "jsonl")
        write_rows(self.D / "ok_sample.jsonl", ok, "jsonl")
        dump(self.D / "weakness.json", W)
        dump(self.D / "learnability.json", learn)
        dump(self.D / "diagnosis.json", {**summ, "findings": F})
        (self.D / "diagnosis.md").write_text(dg.to_markdown(summ, W, learn, F, fails, spec, f"{self.d['model']} on the pool"))
        (self.out / "recipes").mkdir(exist_ok=True)
        rec = {"time": _now(), "source": "diagnosis", "hash": "diagnosis", "name": "diagnosis",
               "summary": {k: summ[k] for k in ("rows", "FN", "FP", "threshold")},
               "types": {t["key"]: t["size"] for t in W["types"]}, "findings": [f["issue"] for f in F]}
        self._append(rec)
        self.write_report()
        return rec

    def _need_diag(self):
        if not (self.D / "diagnosis.json").exists():
            raise RuntimeError("no diagnosis: run `dgen diagnose` first")

    def diagnosis_summary(self):
        p = self.D / "diagnosis.json"
        return json.loads(p.read_text()) if p.exists() else None

    def findings(self):
        d = self.diagnosis_summary()
        return d.get("findings", []) if d else []

    def W(self):
        return json.loads((self.D / "weakness.json").read_text())

    def learn(self):
        p = self.D / "learnability.json"
        return json.loads(p.read_text()) if p.exists() else None

    # ---------------- generation ----------------
    def generated(self) -> dict:
        return {r["hash"]: r for r in self.archive() if r["source"] == "recipe"}

    def generate(self, raw: dict, *, path=None, log=print) -> dict:
        self._need_diag()
        spec = normalize(raw)
        h = spec_hash(spec)
        done = self.generated()
        if h in done:
            log(f"{h} {spec['name']}: already generated (same content as {done[h]['name']}), skipped")
            return done[h]
        A = self.out / "arms" / h
        if (A / "quality_summary.json").exists():
            raise FileExistsError(f"{A} exists but is not in the archive; leave it and investigate")
        ds = self.fitted()
        fails = read_rows(self.D / "failures.jsonl", "jsonl")
        W, learn = self.W(), self.learn()
        t, prm = spec["target"], spec["params"]
        types = list(t["types"]) or None
        skipped = []
        skip_ext = ()
        if t["skip_hard_share"] is not None and learn and spec["method"] == "external":
            hs = learn.get("by_type", {})
            skip_ext = tuple(k for k, d in hs.items() if d.get("hard") is not None and d["hard"] > t["skip_hard_share"])
            skipped = sorted(skip_ext)
        if t["skip_hard_share"] is not None and learn and spec["method"] in gen.TARGETED:
            hs = learn.get("by_type", {})
            allowed = [x["key"] for x in W["types"] if x["kind"] in t["kinds"] and (types is None or x["key"] in types)]
            keep = [k for k in allowed if (hs.get(k, {}).get("hard") or 0) <= t["skip_hard_share"]]
            skipped = sorted(set(allowed) - set(keep))
            if not keep:
                raise ValueError(f"every targeted type has a CLLM hard share above {t['skip_hard_share']}: {skipped}")
            types = keep
        ext = read_rows(self._p(prm["external"]), "jsonl") if spec["method"] == "external" else None
        eprov = read_rows(self._p(prm["provenance"]), "jsonl") if spec["method"] == "external" and prm["provenance"] else None
        rows, prov, stats = gen.generate(ds, spec["method"], int(spec["n"]), fails, self.rows("train"), W, t["kinds"], types,
                                         t["alloc"], prm["label"], prm["k"], external=ext, provenance=eprov,
                                         skip_types=skip_ext, seed=int(spec["seed"]), prefix=f"syn{h[:6]}")
        stats["skipped_types_hard_share"] = skipped
        filt = spec["filter"] if spec["filter"] is not None else self.qcfg["filter"]
        checks = list(dict.fromkeys(list(self.qcfg["checks"]) + list(filt)))
        prov_by = {p["id"]: p for p in prov}
        kept, flags, qs, self._ref = quality.run_checks(ds, rows, prov_by, self.rows("train") + self.rows("pool"),
                                                        self.rows("leak_check_rows"), checks, filt,
                                                        getattr(self, "_ref", None), self.qcfg["cllm_threshold"])
        A.mkdir(parents=True, exist_ok=True)
        dump(A / "recipe.json", {**spec, "_hash": h, "_source_file": str(path) if path else None})
        write_rows(A / "synthetic.jsonl", rows, "jsonl")
        write_rows(A / "provenance.jsonl", prov, "jsonl")
        dump(A / "stats.json", stats)
        write_rows(A / "flags.jsonl", flags, "jsonl")
        write_rows(A / "verified.jsonl", kept, "jsonl")
        (A / "removed_ids.txt").write_text("".join(f["id"] + "\n" for f in flags if f["removed"]))
        dump(A / "quality_summary.json", qs)
        if kept and not (A / "spotcheck.csv").exists():
            seeds = {ds.id(r): r for r in fails + self.rows("train")}
            sheet = spotcheck.make(ds, kept, {f["id"]: f for f in flags}, prov_by, seeds, self.scfg["n"], int(spec["seed"]))
            with open(A / "spotcheck.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=spotcheck.COLS)
                w.writeheader()
                w.writerows(sheet)
        self.write_quality_report(h)
        rec = {"time": _now(), "source": "recipe", "hash": h, "name": spec["name"], "spec": spec,
               "stats": {k: v for k, v in stats.items() if k != "args"}, "quality": qs,
               "findings_at_time": [f["issue"] for f in self.findings()]}
        self._append(rec)
        self.write_report()
        log(f"{h} {spec['name']}: {spec['method']} generated {qs['n']}, kept {qs['kept']} "
            f"(by label {qs['kept_by_label']}); report {A / 'quality_report.md'}")
        return rec

    def generate_proposals(self, log=print) -> list[dict]:
        out = []
        for p in sorted((self.out / "recipes").glob("*.y*ml")) + sorted((self.out / "recipes").glob("*.json")):
            raw = load_mapping(p)
            raw.setdefault("name", p.stem)
            try:
                out.append(self.generate(raw, path=p, log=log))
            except (RecipeError, ValueError) as e:
                log(f"skip recipe {p.name}: {e}")
        if not out:
            log(f"no recipes in {self.out / 'recipes'}: write 1-4 recipe files (with note:) first")
        return out

    def write_quality_report(self, h, diffs=None):
        A = self.out / "arms" / h
        rd = lambda p: json.loads(p.read_text()) if p.exists() else None  # noqa: E731
        T = self.out / "train"
        bld = None
        for b in T.glob("*/build_report.json") if T.exists() else []:
            r = json.loads(b.read_text())
            if r.get("recipe") == h:
                bld = r
        if diffs is None:
            diffs = [{**x, "baseline_name": c["baseline"], "split": "test" if c["source"] == "final_test" else "val"}
                     for c in self.archive() if c["source"] in ("compare", "final_test")
                     for x in c["result"]["diffs"] if c["recipes"].get(x["run"]) == h]
        md = report.quality_markdown(rd(A / "recipe.json")["name"], rd(A / "stats.json"), rd(A / "quality_summary.json"),
                                     spotcheck.status(A / "spotcheck.csv"), self.learn(), bld, diffs, rd(A / "recipe.json"))
        (A / "quality_report.md").write_text(md)

    # ---------------- training file ----------------
    def build(self, h, name=None) -> dict:
        if h not in self.generated():
            raise KeyError(f"recipe {h} is not in the archive")
        name = name or f"{self.generated()[h]['name']}_{h[:6]}"
        T = self.out / "train" / name
        ds = self.fitted()
        dst = T / f"train.{ds.fmt}"
        if dst.exists() or (T / "build_report.json").exists():
            raise FileExistsError(f"{T} exists, not overwriting")
        add = read_rows(self.out / "arms" / h / "verified.jsonl", "jsonl")
        rows, rep = build_mod.build(ds, self.rows("train"), add, self.rows("leak_check_rows"), int(self.cfg.get("seed", 0)))
        rep.update(recipe=h, name=name, time=_now())
        dump(T / "build_report.json", rep)
        if rep["ok"]:
            write_rows(dst, rows, ds.fmt)
        self.write_quality_report(h)
        return rep

    # ---------------- comparisons ----------------
    def _regions(self, key, ids):
        if not self.d.get(key) or not (self.D / "weakness.json").exists():
            return None
        T = weakness.Types(self.W())
        ds = self.fitted()
        by = {ds.id(r): r for r in self.rows(key)}
        if not set(ids) <= set(by):
            return None
        return T.region(ds.matrix([by[i] for i in ids]))

    def _compare(self, runs: dict, baseline: str, split: str, allow_test=False):
        names = dict(runs)
        sc = {k: load_scores(self.scores_dir, v, self.splits[split], test_split=self.splits["test"], allow_test=allow_test)
              for k, v in names.items()}
        val = {k: load_scores(self.scores_dir, v, self.splits["val"], test_split=self.splits["test"]) for k, v in names.items()}
        thr = cmp.thresholds(val)
        b = self.ccfg["bootstrap"]
        base = sc[baseline]
        strata = base["step"].values if "step" in base.columns else None
        regions = self._regions(f"{split}_rows", list(base["id"]))
        res = cmp.compare(sc, baseline, thr, metrics_list=self.ccfg["metrics"], strata=strata, reps=int(b.get("reps", 1000)),
                          seed=int(b.get("seed", 20261121)), level=float(b.get("level", 0.95)), regions=regions)
        mlo = float(self.ccfg["accept"].get("min_lo", 0.0))
        for x in res["diffs"]:
            if x["metric"] == self.ccfg["primary"]:
                x["passes_accept"] = x["lo"] is not None and (x["lo"] > mlo if cmp.HIGHER[x["metric"]] else x["hi"] < -mlo)
        return res

    def _recipes_of(self, runs, recipes):
        gen_ = self.generated()
        out = {}
        for k in runs:
            h = (recipes or {}).get(k, k)
            if h in gen_:
                out[k] = h
        return out

    def compare(self, runs: dict, baseline: str, tag: str, recipes=None) -> dict:
        C = self.out / "compare" / tag
        if C.exists():
            raise FileExistsError(f"{C} exists: use a new --tag")
        res = self._compare(runs, baseline, "val")
        rmap = self._recipes_of(runs, recipes)
        rec = {"time": _now(), "source": "compare", "hash": f"compare:{tag}", "tag": tag, "baseline": baseline, "runs": runs,
               "recipes": rmap, "primary": self.ccfg["primary"], "result": res}
        C.mkdir(parents=True)
        dump(C / "compare.json", rec)
        (C / "compare.md").write_text(cmp.to_markdown(res, f"Compare on val: {tag}",
                                                      "val is optimistic (checkpoints were chosen on val): rank, do not estimate"))
        self._append(rec)
        for h in set(rmap.values()):
            self.write_quality_report(h)
        self.write_report()
        return rec

    def final_test(self, runs: dict, baseline: str, tag: str, recipes=None, again=False) -> dict:
        path = self.out / "final_test.json"
        if path.exists() and not again:
            raise RuntimeError(f"{path} exists: test was already used once in this run. --again only with the user's approval")
        res = self._compare(runs, baseline, "test", allow_test=True)
        rmap = self._recipes_of(runs, recipes)
        rec = {"time": _now(), "source": "final_test", "hash": f"final_test:{tag}", "tag": tag, "baseline": baseline,
               "runs": runs, "recipes": rmap, "primary": self.ccfg["primary"], "result": res, "again": bool(again)}
        F = self.out / "final_test" / tag
        F.mkdir(parents=True, exist_ok=again)
        dump(F / "final_test.json", rec)
        (F / "final_test.md").write_text(cmp.to_markdown(res, f"Final test: {tag}", "test, refused a second time without --again"))
        dump(path, {"tag": tag, "time": rec["time"], "runs": runs, "baseline": baseline})
        self._append(rec)
        for h in set(rmap.values()):
            self.write_quality_report(h)
        self.write_report()
        return rec

    # ---------------- records and reports ----------------
    def record(self, h, title=None) -> Path:
        gen_ = self.generated()
        if h not in gen_:
            raise KeyError(f"recipe {h} is not in the archive")
        out = self.out / "records" / f"{gen_[h]['name']}_{h}.md"
        if out.exists():
            raise FileExistsError(f"{out} exists: records are kept, not rewritten")
        diffs = [{**x, "baseline_name": c["baseline"], "split": "test" if c["source"] == "final_test" else "val"}
                 for c in self.archive() if c["source"] in ("compare", "final_test")
                 for x in c["result"]["diffs"] if c["recipes"].get(x["run"]) == h]
        r = gen_[h]
        action = f"recipe `{h}` ({r['spec']['method']}, n={r['spec']['n']}, target {r['spec']['target']}): {r['spec'].get('note') or ''}"
        md = report.record_markdown(title or f"{r['name']} ({h})", self.diagnosis_summary(), self.W(), r["quality"], diffs, action,
                                    self.findings())
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md)
        return out

    def write_report(self) -> Path:
        recs = self.archive()
        for r in recs:
            if r["source"] == "recipe":
                s = spotcheck.status(self.out / "arms" / r["hash"] / "spotcheck.csv")
                r["spotcheck"] = "—" if not s.get("exists") else (f"ok {s['ok_rate']:.0%}" if s["done"] else f"{s['filled']}/{s['rows']}")
        p = self.out / "report.md"
        self.out.mkdir(parents=True, exist_ok=True)
        p.write_text(report.run_markdown(self, recs))
        return p
