"""Quality report (markdown) for one generated set: generation, checks, filtering, spot-check, optional A/B.

  python quality_report.py --name noise --gen ARMS/noise/stats.json --quality VER/noise/quality_summary.json
         [--spotcheck VER/noise/spotcheck.csv] [--learnability VER/learnability.json] [--build TRAIN/noise/build_report.json]
         [--significance AB/significance.csv] --out VER/noise/quality_report.md

Derived file: it may be regenerated (e.g. after the spot-check sheet is filled in), so it IS overwritten.
Warnings are raised for: discriminability AUC > 0.9, CLLM hard share > 30% for a label, kept < 50% of generated,
leaks into eval, a spot-check ok-rate below 90% or a sheet not yet filled in.
"""
import argparse
import datetime
import json
from pathlib import Path

from spotcheck import status


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def build(name, gen=None, q=None, spot=None, learn=None, bld=None, sig=None):
    L = [f"# 质量报告：{name}", "", f"生成日期 {datetime.date.today()}", ""]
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
    if sig is not None and len(sig) and (sig["run"] == name).any():
        sig = sig[sig["run"] == name]
    if sig is not None and len(sig):
        L += ["## 6. A/B 结果（test）", "", "| 对比 | 指标 | 差值 [95% 区间] | 显著 |", "|---|---|---|---|"]
        for r in sig.itertuples():
            L.append(f"| {r.run} vs {r.baseline} | {r.metric} | {r.diff:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] | {'是' if r.significant else '否'} |")
        L.append("")
    L = L[:4] + (["## 警示", ""] + [f"- {w}" for w in warn] + [""] if warn else ["无警示。", ""]) + L[4:]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    for k in ["gen", "quality", "spotcheck", "learnability", "build", "significance"]:
        ap.add_argument(f"--{k}", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rd = lambda p: json.loads(Path(p).read_text()) if p and Path(p).exists() else None  # noqa: E731
    sig = None
    if a.significance and Path(a.significance).exists():
        import pandas as pd
        sig = pd.read_csv(a.significance)
    md = build(a.name, rd(a.gen), rd(a.quality), status(a.spotcheck) if a.spotcheck else None, rd(a.learnability),
               rd(a.build), sig)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
