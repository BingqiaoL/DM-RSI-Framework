# 生成方法和质量检查

## 生成方法（`method:`）

只收 Stage 1 在 Elephant 上实际跑过的方法。结果见 `VERSIONS.md`（test AUPRC，相对 C0 0.452，都没过 CLLM）。

| 方法 | Stage 1 | 原理 | 针对失败 | 出处 | Stage 1 结果 |
|---|---|---|---|---|---|
| `hard` | C2 | 困难样本挖掘：把诊断池里的真实失败行直接加进训练 | 是 | hard example mining | −0.104（显著变差；真实 FN 有 21% 是 CLLM hard） |
| `smote` | C1 | SMOTE：目标类训练行和它的近邻之间插值 | 否 | Chawla et al., JAIR 2002 | +0.021（AUROC +0.047 显著）；最好的非 LLM 方法 |
| `borderline` | M1 | Borderline-SMOTE-1：只从近邻多数是另一类的边界行插值 | 部分 | Han et al., ICIC 2005 | −0.035 |
| `external` | M2 / M3 | 接入 LLM 生成的行（M2 逐条仿写、M3 按簇的错误模式生成），这里只做修复、检查和来源记录 | 是 | LLM2LLM（Findings of ACL 2024）、PaDA-Agent（NeurIPS 2025 workshop） | M2 −0.088；**M2 + CLLM +0.005，相对 M2 +0.093**；M3 −0.043 |

**`external` 的完整说明**（提示词、评审校准、怎么跑、怎么接进来、费用、教训）见 [`external_llm.md`](external_llm.md)。

共同规则：
- 种子只用真实行；标签跟随种子。
- 生成器（LLM）和评审要来自不同厂商。
- 每组新增条数相同。
- 一律过 CLLM：Stage 1 里不筛的组大多变差或持平。

其他方法（扰动、定向插值、CTGAN 等）没有在 Stage 1 跑过，不收进来，放 future work。

## 质量检查（运行配置 `quality.checks` 和配方的 `filter`）

| 检查 | 回答的问题 | 默认删样本 | 出处 | Stage 1 证据 |
|---|---|---|---|---|
| `rules` | 是否满足 schema 的约束 | 是 | — | 所有组 100% 通过，但抓不到标签问题 |
| `dedup` | 是否内部重复、和 val/test 相同（泄漏），或者是合成方法产生的、和真实行一模一样的副本 | 是 | — | — |
| `distance` | 离最近的同标签真实行有多远（单位是真实行之间的典型距离），超过真实行 p99 的记为"过远" | 否 | DCR 的变体 | — |
| `discriminability` | 分类器能否区分生成行和真实行（AUC，0.5 表示分不开） | 只报告 | C2ST（Lopez-Paz & Oquab, ICLR 2017） | M3 0.99、M2 0.91–0.94、C1 0.83 |
| `cllm` | 标签是否和相似真实行的规律冲突。参考模型只用真实数据训练，5 折交叉拟合；confidence ≤ 0.2 且 aleatoric ≤ 0.2 判为 hard | **是** | CLLM（Seedat et al., ICML 2024） | 唯一在 Elephant 上验证过有效：M2 → M2cllm +0.093 |
| `cleanlab` | 在真实 + 生成数据上，样本外概率意义下最可能标错的行（需安装 cleanlab） | 否 | Confident Learning（Northcutt et al., JAIR 2021） | 标出比例最低（1–7%），与下游排序最一致（不显著） |
| 人工抽检 | 最后一道把关 | 不自动删 | — | 表已生成，待人工完成 |
| A/B | 加进训练后有没有用 | — | — | 唯一的最终标准 |

AUM、Data-IQ（需要 torch）在 `history/0.1/verify.py` 里，Stage 1 用过（只报告，不删样本），本版没有收进来。
