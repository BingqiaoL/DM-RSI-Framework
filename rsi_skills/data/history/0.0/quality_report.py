"""One quality report per arm (Markdown, Chinese), gathering every verification layer:
generation stats -> rule QC -> LLM realism judge -> discriminability (synthetic vs real) -> label credibility
(verify.py) -> human spot-check (spotcheck.py) -> downstream result (optional, from report.py comparison.csv).

  python quality_report.py --arm M2 --arm_dir ARMS/M2 --qc train_M2/qc_report.json --verify_dir OUT/M2
         [--judge_threshold ARMS/judge_threshold.json] [--spotcheck OUT/M2/spotcheck_50.jsonl]
         [--comparison report/comparison.csv --run_key M2] --out OUT/M2/quality_report.md

Warning marks use heuristics from Stage 1 (address features, Elephant-1): they are prompts to look, not hard gates.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from spotcheck import status as spot_status
from verify import load_provenance, read

WARN_DISC_AUC = 0.90        # synthetic vs real separable -> generator drifted (M3: 0.99)
WARN_CLLM_HARD_Y1 = 0.20    # share of added illicit rows CLLM calls "hard" (M2: 0.53, M3: 0.76; C1: 0.11)


def pct(x):
    return f"{100 * x:.1f}%"


def build(arm, arm_dir, qc, verify_dir, judge_thr=None, spot=None, comparison=None, run_key=None, downstream=None):
    """downstream: optional list of (label, comparison.csv, method key) shown in section 7; default (comparison, run_key)."""
    arm_dir = Path(arm_dir)
    L = [f"# 质量报告：{arm}", ""]
    warns = []
    stats = []
    for tag, p in [("主批次", arm_dir / "stats.json"), ("补足批次", arm_dir / "topup" / "stats.json")]:
        if p.exists():
            stats.append((tag, json.loads(p.read_text())))
    prov = load_provenance(arm_dir)
    vs = json.loads((Path(verify_dir) / "verify_summary.json").read_text()) if verify_dir else None

    # 1 generation
    L += ["## 1. 生成", ""]
    if vs:
        lc = vs["label_counts"]
        L.append(f"- 新增 {vs['n']} 条：illicit {lc.get('1', lc.get(1, 0))}，licit {lc.get('0', lc.get(0, 0))}")
    for tag, s in stats:
        if "rounds" in s:
            calls = sum(r["calls"] for r in s["rounds"])
            cand = sum(r["candidates"] for r in s["rounds"])
            kept = sum(r["kept"] for r in s["rounds"])
            L.append(f"- {tag}（{s.get('mode', '')}）：API 调用 {calls}，候选 {cand}，保留 {kept}；"
                     f"规则不通过 {s.get('rule_fail', 0)}，评审不通过 {s.get('judge_fail', 0)}，调用失败 {s.get('call_errors', 0)}"
                     + (f"，FN 缺 {s['FN_short']}" if s.get("FN_short") else "") + (f"，FP 缺 {s['FP_short']}" if s.get("FP_short") else ""))
        else:
            L.append(f"- 生成参数：{json.dumps(s, ensure_ascii=False)}")
    kinds = Counter(p.get("seed_kind") for p in prov.values() if p.get("seed_kind"))
    if kinds:
        L.append(f"- 种子类型：{dict(kinds)}（种子全部是诊断池中的真实失败样本）")
    L.append("")

    # 2 rules
    L += ["## 2. 规则 QC", ""]
    if qc:
        L.append(f"- 规则不通过 {qc.get('rule_fail')} 条，格式错误 {qc.get('bad_shape')} 条，"
                 f"与 val/test 特征重复 {qc.get('eval_feature_duplicates')} 条，训练文件 {qc.get('rows')} 行")
        if qc.get("rule_fail") or qc.get("bad_shape") or qc.get("eval_feature_duplicates"):
            warns.append("规则 QC 有不通过的样本")
    else:
        L.append("- （无 qc_report.json）")
    L.append("")

    # 3 judge
    L += ["## 3. LLM 真实性评审（与生成器不同厂商，只评\"像不像真的\"，不评标签）", ""]
    js = Counter(p.get("judge") for p in prov.values() if p.get("judge") is not None)
    if js:
        L.append(f"- 分数分布（1–10）：{dict(sorted(js.items()))}")
        if judge_thr:
            L.append(f"- 阈值 {judge_thr['threshold']}：用 {judge_thr['n']} 条真实样本校准，使真实样本通过率约 {pct(judge_thr['target_real_pass'])}")
    else:
        L.append("- 本组不经 LLM 评审（非 LLM 生成）")
    L.append("")

    # 4 discriminability
    L += ["## 4. 可区分性（合成 vs 真实，同标签，分类器 AUC；0.5 = 无法区分）", ""]
    da = (qc or {}).get("discriminability_auc", {})
    for k, v in da.items():
        mark = " ⚠" if v > WARN_DISC_AUC else ""
        L.append(f"- {k}：{v:.3f}{mark}")
        if v > WARN_DISC_AUC:
            warns.append(f"可区分性 AUC {k} = {v:.2f} > {WARN_DISC_AUC}：合成样本和真实样本很容易区分")
    L.append("")

    # 5 label credibility
    L += ["## 5. 标签可信度（verify.py）", ""]
    if vs:
        L.append("| 方法 | 可疑比例 | illicit 部分 | licit 部分 |")
        L.append("|---|---|---|---|")
        for m, r in vs["flag_rate"].items():
            bl = vs["flag_rate_by_label"][m]
            L.append(f"| {m} | {pct(r)} | {pct(bl['1']) if '1' in bl else '—'} | {pct(bl['0']) if '0' in bl else '—'} |")
        L.append("")
        if "cllm_groups" in vs:
            g = vs["cllm_groups"]
            L.append(f"- CLLM 分组：easy {pct(g['easy'])}，ambiguous {pct(g['ambiguous'])}，hard {pct(g['hard'])}")
        if vs.get("jaccard"):
            L.append("- 方法间重合（Jaccard）：" + "，".join(f"{k} {v:.2f}" for k, v in vs["jaccard"].items() if v is not None))
        L.append(f"- 筛选：按 **{vs['filter']}** 删掉 {vs['removed']} 条（按标签 {vs['removed_by_label']}），保留 {vs['kept']} 条 → `verified.jsonl`")
        c1 = vs["flag_rate_by_label"].get("cllm", {}).get("1")
        if c1 is not None and c1 > WARN_CLLM_HARD_Y1:
            warns.append(f"新增 illicit 中 CLLM 判为 hard 的比例 {pct(c1)} > {pct(WARN_CLLM_HARD_Y1)}：与真实数据标签冲突的多，"
                         "不筛直接训练有风险（Stage 1：M2 不筛 −0.088，筛后 +0.093 vs M2）")
    else:
        L.append("- （未运行 verify.py）")
    L.append("")

    # 6 human spot-check
    L += ["## 6. 人工抽检", ""]
    st = spot_status(spot) if spot else None
    if st is None:
        L.append("- 未生成抽检表")
        warns.append("没有人工抽检表")
    else:
        n, done, c = st
        if done < n:
            L.append(f"- **待人工抽检**：`{Path(spot).name}` 共 {n} 条，已填 {done} 条。在每行的 `verdict` 填 ok / wrong_label / unrealistic / duplicate")
            warns.append("人工抽检未完成")
        else:
            L.append(f"- 已完成 {n} 条：{c}")
            bad = n - c.get("ok", 0)
            if bad:
                warns.append(f"人工抽检中 {bad} / {n} 条有问题")
    L.append("")

    # 7 downstream
    ds = list(downstream or [])
    if not ds and comparison and run_key:
        ds = [("不筛选，全部新增样本", comparison, run_key)]
    lines = []
    for lab, csvp, key in ds:
        rows = {r["method"]: r for r in csv.DictReader(open(csvp))}
        if key in rows:
            r = rows[key]
            lines.append(f"- {lab}（{key}）：AUPRC {float(r['AUPRC']):.3f}（相对 C0 {float(r['dAUPRC_vs_C0']):+.3f} {r['dAUPRC_CI']}），"
                         f"AUROC {float(r['AUROC']):.3f}，F1 {float(r['F1']):.3f}")
    if lines:
        L += ["## 7. 下游结果（test，Elephant-1 重训）", ""] + lines + [""]

    L += ["## 结论", ""]
    L += [f"- ⚠ {w}" for w in warns] if warns else ["- 各层均未发现需要注意的问题"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--arm_dir", required=True)
    ap.add_argument("--qc", default="")
    ap.add_argument("--verify_dir", default="")
    ap.add_argument("--judge_threshold", default="")
    ap.add_argument("--spotcheck", default="")
    ap.add_argument("--comparison", default="")
    ap.add_argument("--run_key", default="")
    ap.add_argument("--downstream", default="", help="label|comparison.csv|key;label|csv|key (overrides --comparison)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    qc = json.loads(Path(a.qc).read_text()) if a.qc and Path(a.qc).exists() else None
    jt = json.loads(Path(a.judge_threshold).read_text()) if a.judge_threshold and Path(a.judge_threshold).exists() else None
    ds = [tuple(x.split("|")) for x in a.downstream.split(";")] if a.downstream else None
    md = build(a.arm, a.arm_dir, qc, a.verify_dir or None, jt, a.spotcheck or None, a.comparison or None, a.run_key or None, ds)
    Path(a.out).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
