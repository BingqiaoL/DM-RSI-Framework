#### Data Generation & Feedback Skill（团队任务说明，Stage 1）

**Stage 1：跑通生成闭环（V0）**

- 内容：
  - 从现有预测文件中提取失败 case，做简单的弱点归类；
  - 实现 1～2 种基础生成方法（例如困难样本挖掘 + 扰动生成）；
  - 加上基本的质量过滤和人工抽检；
  - 加入训练并完成一次 A/B 对比。
- 交付：
  - Data Generation Skill V0，输入是模型预测和训练数据，输出是生成的数据加一份质量报告；
  - 一批经过核验的生成样本；
  - 一次 A/B 结果；
  - 一份 RSI Learning Record。

**和 `dgen` 的对应**

| 要求 | 命令 / 文件 |
|---|---|
| 提取失败 case、弱点归类 | `dgen diagnose` → `diagnosis/failures.jsonl`、`weakness.json`、`diagnosis.md` |
| 困难样本挖掘 + 扰动生成 | 配方 `method: hard`（困难样本）、`method: external`（LLM 以真实失败为种子改写，即扰动；见 `reference/external_llm.md`），另有 smote / borderline 作对照 |
| 质量过滤 + 人工抽检 | `dgen generate` → `flags.jsonl`、`verified.jsonl`、`spotcheck.csv`、`quality_report.md` |
| 加入训练、A/B 对比 | `dgen build` → 你的训练流程 → `dgen compare`（val）、`dgen final-test`（test） |
| RSI Learning Record | `dgen record` |

Stage 1 的实施方案见 `stage1_plan.md`。Stage 2（生成策略自进化，Skill V1：按"弱点类型 → 生成策略 → 收益"的记录自动选配方）不在本版范围内。
