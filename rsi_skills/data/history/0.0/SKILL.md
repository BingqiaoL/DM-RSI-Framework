---
name: data-generation-rsi
description: 失败驱动的训练数据生成与核验（Decision Model RSI · Data Generation · Stage 1 / V0）。输入模型在诊断池上的预测和训练数据，找出失败样本并归类，用五种方式之一补数据（SMOTE、Borderline-SMOTE、真实困难样本、LLM2LLM 式仿写、PaDA 式按模式生成），经过规则 QC、LLM 真实性评审、可区分性、标签可信度（CLLM / cleanlab / AUM / Data-IQ）和人工抽检，输出核验后的数据和一份质量报告；再从基座重训并做 A/B 对比。
---

# Data Generation RSI Skill — V0

## 1. 输入 / 输出

| | 内容 |
|---|---|
| **输入** | ① 训练数据（OneJev jsonl）；② 诊断池：同期、模型没见过的带标签数据；③ 模型在诊断池和 val 上的预测（parquet：id, y, p） |
| **输出（每组）** | `synthetic.jsonl`（与训练行格式完全一致）、`provenance.jsonl`（种子 / 伙伴 / 簇 / 评审分）、`stats.json`；核验后 `verified.jsonl`、`flags.jsonl`、`removed_ids.txt`、`verify_summary.json`；人工抽检表 `spotcheck_50.jsonl`；**质量报告 `quality_report.md`**；训练文件 `train_<arm>/train.jsonl` + `qc_report.json` |
| **对比** | `comparison.md`：test 指标、相对基线的配对 bootstrap 区间、按失败簇的召回 / 误报率 |

## 2. 流程

```
诊断失败 ──► ① 能不能学 ──► 生成 ──► 规则 QC ──► LLM 真实性评审 ──► 可区分性 ──► ② 标签可信度筛选 ──► 人工抽检 ──► 质量报告
                                                                                                                │
                                                                     对比报告 ◄── 选 checkpoint + 打分 ◄── 从基座重训 ◄┘
```

| 步骤 | 代码 | 说明 |
|---|---|---|
| 0. 诊断池 | `make_pool.py <data_dir> <out_dir>` | 训练集中不在训练子集里的行（不用 val/test） |
| 1. 诊断失败 | `diagnose.py --pool_rows --pool_scores --val_scores --out` | 阈值取 val 上 F1 最高点；输出 FN / FP（`failures.jsonl`，含高置信错误和边界样本标记）、答对样本参照（`ok_sample.jsonl`）、`diagnosis.json` |
| 1'. 弱点归类 | `gen_llm.cluster_failures` + `analyse_clusters` | FN、FP 分别 KMeans（按 silhouette 选 k），LLM 对每簇对比答对样本归纳"错误模式 + 生成策略"；簇也用于在 test 上按区域看指标 |
| 2. 能不能学 | `verify.learnability` | 用 CLLM 参考模型给真实失败样本打分；hard 比例高的簇说明标签冲突，**不宜针对生成** |
| 3. 生成 | `run_gen_nonllm.py`（C1 / M1 / C2）、`run_gen_llm.py`（M2 / M3）、`topup_llm.py`（补足数量） | 见第 3 节 |
| 4. 规则 QC + 训练文件 | `build_train.py` | 字段约束（`qc.RULES`，在真实数据上 100% 成立）、格式、与 val/test 去重、可区分性 AUC；基础训练集 + N 条，固定 seed 打乱 |
| 5. 标签核验 + 筛选 | `verify.py` / `run_verify.py` | 见第 4 节；默认按 CLLM 筛 |
| 6. 人工抽检 | `spotcheck.py` | 从核验后的样本按标签分层抽 50 条，人工填 `verdict` |
| 7. 质量报告 | `quality_report.py`（`run_verify.py` 自动调用） | 汇总 1–6 各层结果和警示 |
| 8. 重训 | PBS `dg_train_*.pbs` | 每组都**从基座**重训，配方与基线完全相同 |
| 9. 选 checkpoint + 打分 | PBS `dg_sel_*.pbs` | val_sub 选 checkpoint，打 val + test |
| 10. 对比 | `report.py` | 配对 bootstrap（按共享最新交易聚类）、第 43 步前后、失败簇区域 |

## 3. 生成方法

| 组 | 方法 | 原理 | 代码 | 标签 | Stage 1 结果（test AUPRC，相对 C0 0.452） |
|---|---|---|---|---|---|
| C1 | SMOTE | 在少数类样本与其 k 近邻之间插值，随机增加 illicit | `gen_smote.py`（method=smote） | 全部 illicit | 0.473（+0.021，不显著）；**AUROC +0.047 显著** |
| M1 | Borderline-SMOTE-1 | 只从"近邻多数是另一类"的边界 illicit 样本插值 | `gen_smote.py`（method=borderline） | 全部 illicit | 0.417（−0.035） |
| C2 | 真实困难样本 | 直接把诊断池中的真实 FN / FP 加进训练集，作为合成方法的参照 | `run_gen_nonllm.py` | FN→illicit，FP→licit | 0.347（**−0.104 显著**） |
| M2 | LLM2LLM 式逐条仿写 | 每条真实失败样本作为种子，告诉 LLM"模型把这条判错了"，生成 5 个变体（以特征增量表示），合并后修复约束 | `gen_llm.py`（mode M2） | 沿用种子标签 | 0.363（**−0.088 显著**）；**经 CLLM 筛选后 0.456，相对 M2 +0.093 显著，F1 相对 C0 +0.051 显著** |
| M3 | PaDA 式按模式生成 | 失败聚类 → LLM 归纳每簇的错误模式和生成策略 → 按模式生成 | `gen_llm.py`（mode M3） | 沿用种子标签 | 0.409（−0.043，接近显著） |

共同规则：
- 种子**只用真实样本**，绝不从合成样本再生成（LLM2LLM 消融）。
- 生成器（Claude `claude-sonnet-5-5`）和评审（OpenAI `gpt-5.4-mini`）**不同厂商**；评审不通过的带理由反馈重新生成，最多 3 轮。
- 所有生成都经 `featurize.repair` 修复字段约束，再过 `qc.check`。
- 每组新增数量相同（Stage 1：N = 2,000，占训练集 5%），真实数据全部保留。

## 4. 核验方法

| 层 | 方法 | 回答的问题 | 代码 | 默认 | Stage 1 证据 |
|---|---|---|---|---|---|
| B 规则 | 领域约束 | 字段是否自洽 | `qc.py` | 必选 | 所有组 100% 通过，但抓不到标签问题 |
| F 评审 | LLM 真实性评审 | 像不像真实地址 | `judge.py` | LLM 生成时必选 | 阈值用 300 条真实样本校准（真实通过率约 90%）；**只评真实性，不评标签**——直接让 LLM 判标签会拒掉几乎所有样本 |
| A 保真度 | 可区分性 AUC（C2ST） | 合成和真实能否被分开 | `qc.discriminability_auc` | 必选 | M3 0.99、M2 0.91–0.94、C1 0.83；> 0.9 报警 |
| D 标签 | **CLLM**（ICML 2024） | 标签是否与真实数据规律冲突 | `verify.py`（cllm） | **默认筛选器** | 唯一在 Elephant 上验证过有效：M2 筛掉 576 条（526 条 illicit）后 +0.093 |
| D 标签 | Confident Learning / cleanlab（JAIR 2021） | 样本外概率下最可能标错的样本 | `verify.py`（cleanlab） | 可选，第二意见 | 标出比例最低（1–7%），排序与下游变化最一致（ρ = −0.8，5 组，不显著） |
| D 标签 | AUM（NeurIPS 2020） | 真实 + 合成混训时是否冲突 | `verify.py`（aum） | 可选 | 标出比例最高（19–44%）；把真实 C2 中约 3/4 的 illicit 判为"标错"，过于激进；结果随参照样本的随机抽取略有波动（±1–2 个百分点） |
| D 标签 | Data-IQ（NeurIPS 2022，经 H-CAT） | easy / ambiguous / hard | `verify.py`（dataiq） | 可选 | 与 AUM 最一致（同一 MLP） |
| 人工 | 人工抽检 | 最后一道把关 | `spotcheck.py` | 必选 | 抽检表已生成，**待人工完成** |
| E 效用 | 下游 A/B | 加进训练后有没有帮助 | PBS + `report.py` | 必选 | 唯一的最终标准；val_sub 预测不了 test，要看 test + 随机对照 + 多 seed |

**CLLM 用法要点**
- 参考模型：XGBoost（100 棵树），**只用真实数据**（训练行 + 诊断池）训练，5 折交叉拟合（按 id 哈希分折）；合成样本跟随其种子所在的折，由没见过该种子的模型打分。
- **参考模型不能是被修复的模型（C0）**：C0 本来就判错了这些样本，会把目标失败全部筛掉。
- 指标：各提升轮次上给定标签的平均概率（置信度）和 mean p(1−p)（偶然不确定性）；两者都 ≤ 0.2 判为 hard 并删除（官方 `get_groups` 默认）。我们的实现与官方 `Curator` 数值一致（单元测试）。
- 局限：这类方法分不清"标错"和"真的难但标签对"；必须由下游 A/B 把关。

## 5. 命令示例（地址特征，Stage 1 路径）

```bash
# 生成（Mac / 登录节点 CPU；LLM 需要 ~/.config/rsi/api_keys.env）
python run_gen_nonllm.py --train train_sub40k.jsonl --failures diag/failures.jsonl --out arms --n 2000 --arms C1,M1,C2
python run_gen_llm.py --failures diag/failures.jsonl --ok diag/ok_sample.jsonl --out arms --n 2000 --arms M2,M3 --keep_threshold 5
# 核验 + 抽检表 + 质量报告
python run_verify.py --train_rows train_sub40k.jsonl --pool_rows pool.jsonl --arms_dir arms \
  --arms C1:synthetic,M1:synthetic,C2:synthetic,M2:synthetic_full,M3:synthetic_full \
  --methods cllm,cleanlab,aum,dataiq --filter cllm --qc_dir qc --comparison report/comparison.csv --out verified
# 训练文件（用核验后的样本时，arms_dir 指向 verified/ 并把 verified.jsonl 作为 synthetic.jsonl）
python build_train.py --base train_sub40k.jsonl --data_dir addr_json_noul --arms_dir arms --pool_ok diag/ok_sample.jsonl \
  --failures diag/failures.jsonl --out json_v2 --arms M2
# 对比
python report.py --res results/elephant --runs C0=...,M2=...,M2cllm=... --test_rows test.jsonl --clusters arms/M3/clusters.json \
  --per_sample per_sample.csv.gz --out report
```

依赖：numpy、scikit-learn、imbalanced-learn、requests、xgboost、cleanlab；AUM / Data-IQ 另需 torch、`aum`，以及 `rsi/third_party/H-CAT`（Data-IQ 类）；CLLM 官方代码在 `rsi/third_party/CLLM`（只用于测试对照）。

## 6. 规则与教训

- 每组从基座重训；真实数据始终保留；新增数量、配方、seed、选 checkpoint 规则对所有组相同；test 冻结。
- **生成 illicit 是风险最大的环节**：四种核验方法都把大量新增 illicit 判为可疑，licit 都 ≤ 16%。
- **生成器会把模糊的失败放大成标签冲突**：CLLM hard 比例——真实失败 21% → 仿写 53% → 按模式 76%。
- 不要只看 AUPRC：Stage 1 中 C1 的 AUROC、M2cllm 的 F1 显著高于 C0，而 AUPRC 持平。
- 看失败簇区域的指标（两极化）：M2cllm 在三个 FN 簇的召回都最高。
- 工程：提交前查磁盘（全参数每个 checkpoint 18G）；token 上限按实测输出长度设。

## 7. 局限 / 待做（Stage 2）

- 只有 seed 0；M2cllm 还缺"随机删除同样数量"的对照；只做了地址特征，交易记录输入（txhist）未做。
- 标签核验的阈值固定（0.2 / 0.2）；可以按下游结果自动调整。
- 生成策略与核验强度的自动选择（bandit）尚未实现。

## 8. 测试

`python tests/test_skill.py`（2,000 条真实样本的 fixture；无网络、无 GPU）：规则在真实数据上成立、修复幂等、SMOTE / Borderline、LLM 变体合并、**CLLM 能识别翻转标签、与官方 CLLM 数值一致、抽检表和质量报告**，共 9 项。
