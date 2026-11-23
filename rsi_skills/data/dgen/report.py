"""Markdown outputs: the quality report of one recipe, the run report, and the RSI Learning Record.

The quality report is a derived file (rewritten whenever its inputs change, e.g. after the spot-check sheet is
filled in). Learning records are never overwritten.
"""
from __future__ import annotations

import datetime

import pandas as pd


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def quality_markdown(name, gen=None, q=None, spot=None, learn=None, bld=None, diffs=None, recipe=None):
    L = [f"# 质量报告：{name}", "", f"生成日期 {datetime.date.today()}" + (f"；配方 `{recipe.get('_hash', '')}`：{recipe.get('note', '')}" if recipe else ""), ""]
    warn = []
    if gen:
        L += ["## 1. 生成", "", f"- 方法：`{gen.get('method')}`；请求 {gen.get('requested')} 条，得到 {gen.get('n')} 条",
              f"- 修复后仍违反规则而丢弃：{sum(gen.get('dropped_by_rule', {}).values())} 次"]
        if gen.get("quota"):
            L.append("- 各弱点类型的配额：" + ", ".join(f"{k} {v}" for k, v in gen["quota"].items()))
        if gen.get("short"):
            L.append(f"- **数量不足**：{gen['short']}")
            warn.append("生成数量不足")
        L.append("")
    if q:
        n = max(1, q["n"])
        L += ["## 2. 质量检查", "", "| 检查 | 结果 |", "|---|---|"]
        if "rules_violating" in q:
            L.append(f"| 规则 | 违反 {q['rules_violating']} 条 |")
        if "dup_internal" in q:
            L.append(f"| 去重 / 泄漏 | 内部重复 {q['dup_internal']}，与 val/test 相同 {q['leak_eval']}，与真实训练期样本相同 {q['copy_of_real']}（其中合成方法产生的 {q.get('synthetic_copy_of_real', 0)}） |")
            if q["leak_eval"]:
                warn.append(f"{q['leak_eval']} 条和 val/test 相同")
        for lab, d in q.get("distance", {}).items():
            L.append(f"| 距离（标签 {lab}） | 到最近真实样本 / 真实样本间典型距离 中位数 {d['median_ratio_to_real_nn']:.2f}；过远 {d['far']} 条 |")
        for lab, v in q.get("discriminability_auc", {}).items():
            L.append(f"| 可区分性 AUC（标签 {lab}） | {v if v is None else f'{v:.3f}'} |")
            if v is not None and v > 0.9:
                warn.append(f"标签 {lab} 的生成样本和真实样本很容易区分（AUC {v:.2f}）")
        for lab, d in q.get("cllm", {}).items():
            L.append(f"| CLLM（标签 {lab}） | easy {pct(d['easy'])} / ambiguous {pct(d['ambiguous'])} / hard {pct(d['hard'])} |")
            if d["hard"] is not None and d["hard"] > 0.3:
                warn.append(f"标签 {lab} 有 {pct(d['hard'])} 和真实规律冲突（CLLM hard）")
        if "cleanlab_issues" in q:
            L.append(f"| cleanlab | {q['cleanlab_issues']} |")
        L += ["", f"- 筛选器：{', '.join(q['filter']) or '无'}；保留 {q['kept']} / {q['n']}（{pct(q['kept'] / n)}），"
              f"按标签 {q['kept_by_label']}"]
        if q["kept"] / n < 0.5:
            warn.append("筛掉了一半以上")
        if q.get("by_type"):
            L.append("- 各弱点类型保留：" + ", ".join(f"{k} {v['kept']}/{v['n']}" for k, v in q["by_type"].items()))
        L.append("")
    if learn:
        L += ["## 3. 失败能不能学（真实失败样本的 CLLM 分组）", "", "| 范围 | n | hard |", "|---|---|---|"]
        for k, d in {**learn.get("by_kind", {}), **learn.get("by_type", {})}.items():
            L.append(f"| {k} | {d['n']} | {pct(d['hard'])} |")
        L.append("")
    L += ["## 4. 人工抽检", ""]
    if spot and spot.get("exists"):
        if spot["done"]:
            L.append(f"- 已完成 {spot['filled']} 条：{spot['counts']}；ok 比例 {pct(spot['ok_rate'])}（标准 ≥ 90%）")
            if spot["ok_rate"] < 0.9:
                warn.append("人工抽检 ok 比例低于 90%")
        else:
            L.append(f"- **待人工抽检**：已填 {spot['filled']} / {spot['rows']}")
            warn.append("人工抽检未完成")
        if spot.get("invalid"):
            L.append(f"- 无法识别的 verdict：{spot['invalid']}")
    else:
        L.append("- 未生成抽检表")
        warn.append("没有人工抽检表")
    L.append("")
    if bld:
        L += ["## 5. 训练文件", "", f"- {bld['rows']} 行 = 基础 {bld['base']} + 新增 {bld['added']}；检查 {'全部通过' if bld['ok'] else '**未通过**'}", ""]
    if diffs:
        L += ["## 6. A/B 结果", "", "| 对比 | 指标 | 差值 [95% 区间] | 显著 |", "|---|---|---|---|"]
        for r in diffs:
            ci = f"{r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]" if r.get("lo") is not None else f"{r['diff']:+.4f}"
            sig = "更好" if r["significant_better"] else "更差" if r["significant_worse"] else "否"
            L.append(f"| {r['run']} vs {r.get('baseline_name', 'baseline')} ({r.get('split', 'val')}) | {r['metric']} | {ci} | {sig} |")
        L.append("")
    L = L[:4] + (["## 警示", ""] + [f"- {w}" for w in warn] + [""] if warn else ["无警示。", ""]) + L[4:]
    return "\n".join(L)


def record_markdown(title, diag=None, W=None, q=None, diffs=None, action="", findings=None):
    L = [f"# RSI Learning Record：{title}", "", f"日期 {datetime.date.today()}", "", "## Failure（失败）", ""]
    if diag:
        L.append(f"- 诊断集 {diag['rows']} 行，阈值 {diag['threshold']:.4f}；FN {diag['FN']}，FP {diag['FP']}"
                 f"（高置信 FN {diag['FN_confident']}，高置信 FP {diag['FP_confident']}）")
    for f in findings or []:
        L.append(f"- finding `{f['issue']}`：{f['evidence']}")
    if W:
        for t in W["types"]:
            s = "; ".join(f"{x['feature']} {x['median_type']:.4g}（答对的 {x['median_correct']:.4g}）" for x in t["signature"][:3])
            L.append(f"- {t['key']}：{t['size']} 个（占 {t['kind']} 的 {100 * t['share_of_kind']:.0f}%）— {s}")
    L += ["", "## Hypothesis（假设）", "", "- TODO：为什么补这类数据能修这些失败", "",
          "## Action（行动）", "", f"- {action or 'TODO：生成方法、条数、筛选器'}"]
    if q:
        L.append(f"- 生成 {q['n']} 条，筛选器 {', '.join(q['filter']) or '无'}，保留 {q['kept']} 条")
    L += ["", "## Result（结果）", ""]
    if diffs:
        for r in diffs:
            ci = f" [{r['lo']:+.4f}, {r['hi']:+.4f}]" if r.get("lo") is not None else ""
            sig = "，显著更好" if r["significant_better"] else "，显著更差" if r["significant_worse"] else ""
            L.append(f"- {r.get('split', 'val')}：{r['run']} vs {r.get('baseline_name', 'baseline')}，{r['metric']} {r['value']:.4f}（{r['diff']:+.4f}{ci}）{sig}")
    else:
        L.append("- TODO：A/B 结果（dgen compare 在 val 上，dgen final-test 在 test 上）")
    L += ["", "## Knowledge（学到什么）", "", "- TODO：哪些有效、哪些无效、原因", "",
          "## Automation（怎么写进 Skill）", "", "- TODO：要固化成默认行为 / 规则 / 新检查的内容", ""]
    return "\n".join(L)


def run_markdown(run, recs: list[dict]) -> str:
    """report.md: the diagnosis in one line, every recipe generated so far, every comparison."""
    d = run.diagnosis_summary()
    L = [f"# Data Generation RSI: {run.cfg['run_name']}", "",
         f"- model `{run.cfg['data']['model']}`; schema `{run.schema_path}`; out `{run.out}`"]
    if d:
        L.append(f"- diagnosis: pool {d['rows']:,} rows, threshold {d['threshold']:.4f}, FN {d['FN']}, FP {d['FP']}; "
                 f"findings: {', '.join(f['issue'] for f in run.findings()) or 'none'}")
    L += [f"- quality filter (default): {run.qcfg['filter']}; CLLM threshold {run.qcfg['cllm_threshold']}",
          "- val comparisons rank recipes but are optimistic (checkpoints were also chosen on val); "
          "only `dgen final-test` (test, once, approved) estimates the gain.", ""]
    gens = [r for r in recs if r["source"] == "recipe"]
    if gens:
        rows = []
        for r in gens:
            q = r["quality"]
            hard = {k: v.get("hard") for k, v in (q.get("cllm") or {}).items()}
            rows.append({"hash": r["hash"], "name": r["name"], "method": r["spec"]["method"], "n": r["spec"]["n"],
                         "generated": q["n"], "kept": q["kept"], "kept_share": pct(q["kept"] / max(1, q["n"])),
                         "cllm_hard_y1": pct(hard.get("1")), "cllm_hard_y0": pct(hard.get("0")),
                         "disc_auc": ", ".join(f"y{k} {v:.2f}" for k, v in (q.get("discriminability_auc") or {}).items() if v is not None) or "—",
                         "spotcheck": r.get("spotcheck", "—"), "note": (r["spec"].get("note") or "")[:60]})
        L += ["## Recipes generated", ""]
        L += _md(pd.DataFrame(rows))
    comps = [r for r in recs if r["source"] in ("compare", "final_test")]
    for c in comps:
        L += ["", f"## {'Final test' if c['source'] == 'final_test' else 'Compare (val)'} `{c['tag']}`: baseline {c['baseline']}", ""]
        prim = [x for x in c["result"]["diffs"] if x["metric"] == c["primary"]]
        for x in prim:
            ci = f"[{x['lo']:+.4f}, {x['hi']:+.4f}]" if x["lo"] is not None else ""
            L.append(f"- {x['run']} (recipe {c['recipes'].get(x['run'], '—')}): {c['primary']} {x['value']:.4f} "
                     f"({x['diff']:+.4f} {ci}){'  PASS' if x.get('passes_accept') else ''}")
    return "\n".join(L) + "\n"


def _md(df):
    f = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)  # noqa: E731
    return ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] + \
           ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)]
