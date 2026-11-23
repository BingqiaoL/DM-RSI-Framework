"""RSI Learning Record: one markdown entry per experiment, pre-filled from the artifacts, with blanks for judgement.

  python learning_record.py --title "noise vs base" --diagnosis DIAG/diagnosis.json --weakness DIAG/weakness.json
         --quality VER/noise/quality_summary.json --significance AB/significance.csv --out RECORD/noise.md

Sections (team template): Failure / Hypothesis / Action / Result / Knowledge / Automation.
Failure and Result are filled from the files; Hypothesis, Knowledge and Automation start as "TODO" lines for a
person (or the agent, then reviewed) to write. Refuses to overwrite (records are kept, not edited in place).
"""
import argparse
import datetime
import json
from pathlib import Path


def build(title, diag=None, W=None, q=None, sig=None, action=""):
    L = [f"# RSI Learning Record：{title}", "", f"日期 {datetime.date.today()}", "", "## Failure（失败）", ""]
    if diag:
        L.append(f"- 诊断集 {diag['rows']} 行，阈值 {diag['threshold']:.4f}；FN {diag['FN']}，FP {diag['FP']}"
                 f"（高置信 FN {diag['FN_high_conf(p<0.1*thr)']}，高置信 FP {diag['FP_high_conf(p>=max(0.9,thr))']}）")
    if W:
        for t in W["types"]:
            s = "; ".join(f"{x['feature']} {x['median_type']:.4g}（答对的 {x['median_correct']:.4g}）" for x in t["signature"][:3])
            L.append(f"- {t['key']}：{t['size']} 个（占 {t['kind']} 的 {100 * t['share_of_kind']:.0f}%）— {s}")
    L += ["", "## Hypothesis（假设）", "", "- TODO：为什么补这类数据能修这些失败", "",
          "## Action（行动）", "", f"- {action or 'TODO：生成方法、条数、筛选器'}"]
    if q:
        L.append(f"- 生成 {q['n']} 条，筛选器 {', '.join(q['filter']) or '无'}，保留 {q['kept']} 条")
    L += ["", "## Result（结果）", ""]
    if sig is not None and len(sig):
        for r in sig.itertuples():
            L.append(f"- {r.run} vs {r.baseline}：{r.metric} {r.value:.4f}（{r.diff:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]）"
                     f"{' 显著' if r.significant else ''}")
    else:
        L.append("- TODO：A/B 结果")
    L += ["", "## Knowledge（学到什么）", "", "- TODO：哪些有效、哪些无效、原因", "",
          "## Automation（怎么写进 Skill）", "", "- TODO：要固化成默认行为 / 规则 / 新检查的内容", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", required=True)
    for k in ["diagnosis", "weakness", "quality", "significance", "action"]:
        ap.add_argument(f"--{k}", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists, not overwriting")
    rd = lambda p: json.loads(Path(p).read_text()) if p else None  # noqa: E731
    sig = None
    if a.significance:
        import pandas as pd
        sig = pd.read_csv(a.significance)
    md = build(a.title, rd(a.diagnosis), rd(a.weakness), rd(a.quality), sig, a.action)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
