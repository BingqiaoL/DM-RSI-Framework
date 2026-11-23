---
name: data-generation-rsi
description: 失败驱动的训练数据生成与核验（Decision Model RSI · Data Generation · Stage 1 / V0.1）。输入模型在诊断池上的预测和训练数据，找出失败样本并归类，先判断这些失败能不能学，再用五种方式之一补数据（SMOTE、Borderline-SMOTE、真实困难样本、LLM2LLM 式仿写、PaDA 式按模式生成），经过规则 QC、LLM 真实性评审、可区分性、标签可信度（CLLM / cleanlab / AUM / Data-IQ）和人工抽检，输出核验后的数据和一份质量报告；再从基座重训并做 A/B 对比。
---

# Data Generation RSI Skill — V0.1

> **版本**：V0.1（2026-11-23）。上一版 V0 是产生 Stage 1 全部结果的版本，完整保存在 `rsi/_snapshots/skill_v0_20261123/`（集群上 `elephant/dg_stage1/skill/` 的副本也是 V0）。V0.1 不改任何算法和默认行为，Stage 1 的数字都能原样复现；改动见第 12 节。

## 1. 何时使用 / 适用范围

**用在**：已有一个训练好的决策模型和它在"没见过的同期带标签数据"上的预测，想知道它错在哪、补什么数据能修、补的数据可不可信。

**已验证的范围**（超出这个范围要先检查下面的假设）：
- 数据：Elliptic++ 地址级，`addr_json_noul` 格式，每行 **55 个**数值特征；二分类（illicit = 1）。
- 模型：Elephant-1 9B 全参数微调；Skill 本身只读预测文件，不依赖模型。

**代码里写死的假设**：

| 假设 | 在哪里 | 换数据时要改 |
|---|---|---|
| 特征名和字段约束（计数为整数、min ≤ median/mean ≤ max ≤ total 等） | `featurize.py`、`qc.RULES` | 是；先跑 `qc.rule_pass_rate_on_real` 确认规则在真实数据上 100% 成立 |
| 训练期是第 1–29 步，新增样本的步数不能超过 29 | `build_train.py --max_step`（默认 29） | 传参即可 |
| 区块号范围约 391000–488000 | `gen_llm.py`、`judge.py` 的提示词 | 是 |
| 生成器 `claude-sonnet-5-5`，评审 `gpt-5.4-mini` | `llm.py` | 可改，但两者必须不同厂商 |
| CLLM 阈值 0.2 / 0.2，5 折 | `verify.py`（`TH`、`K`） | 一般不用改 |

## 2. 输入 / 输出

| | 内容 |
|---|---|
| **输入** | ① 训练数据（OneJev jsonl）；② 诊断池：同期、模型没见过的带标签数据；③ 模型在诊断池和 val 上的预测（parquet 或 csv：id, y, p） |
| **输出（每组）** | `synthetic.jsonl`（与训练行格式完全一致）、`provenance.jsonl`（种子 / 伙伴 / 簇 / 评审分）、`stats.json`；核验后 `verified.jsonl`、`flags.jsonl`、`removed_ids.txt`、`verify_summary.json`；人工抽检表 `spotcheck_50.csv`（填写用）+ `spotcheck_50.jsonl`（完整记录）；**质量报告 `quality_report.md`**；训练文件 `train_<名字>/train.jsonl` + `qc_report.json` |
| **输出（整体）** | `clusters.json`（弱点类型）、`learnability.json`（哪些失败能学）；可选 `control_random.jsonl`（随机删除对照） |
| **对比** | `comparison.md` / `comparison.csv`：test 指标、按失败簇的召回 / 误报率；`significance.csv`：AUPRC、AUROC、F1、第 43 步前后相对基线的配对 bootstrap 区间 |

## 3. 流程

```
诊断失败 ─► 弱点归类 ─► ① 能不能学 ─► 生成 ─► 规则 QC + LLM 真实性评审 ─► ② 标签可信度筛选 ─► 人工抽检 ─► 质量报告
                                                                                                        │
              对比报告 ◄── 选 checkpoint + 打分 ◄── 从基座重训 ◄── 用核验后的数据拼训练文件（规则 QC、可区分性）◄┘
```

| 步骤 | 代码 | 说明 | 在哪跑 | 要先确认吗 |
|---|---|---|---|---|
| 0. 诊断池 | `make_pool.py <data_dir> <out_dir>` | 训练集中不在训练子集里的行（不用 val/test） | 登录节点，CPU | 是（在集群上写新文件） |
| 0'. 给诊断池打分 | PBS（Stage 1：`borealis/dg_j1_score_pool_json.pbs`） | 用当前模型给诊断池打分 | 1 × B200 | **是（提交作业）** |
| 1. 诊断失败 | `diagnose.py` | 阈值取 val 上 F1 最高点；输出 FN / FP（`failures.jsonl`）、答对样本参照（`ok_sample.jsonl`）、`diagnosis.json` | 登录节点或 Mac，CPU | 否 |
| 2. 弱点归类 | `cluster.py`（`--no_llm` 只聚类） | FN、FP 分别 KMeans（按 silhouette 选 k）；LLM 对每簇对比答对样本归纳"错误模式 + 生成策略" | Mac，CPU；每簇约 1 次 API 调用 | 调 API 前确认 |
| 3. 能不能学 | `verify.py learnability` | CLLM 参考模型给**真实**失败样本打分，按 FN/FP、按簇、按每组用到的种子输出。hard 比例高的簇和真实标签冲突，**不宜针对它生成** | Mac，CPU | 否 |
| 4. 生成 | `run_gen_nonllm.py`（C1 / M1 / C2）、`run_gen_llm.py`（M2 / M3）、`topup_llm.py`（补足数量） | 见第 4 节。LLM 生成内含规则修复、规则检查和 LLM 真实性评审 | Mac，CPU | LLM 生成要花钱，先确认预算 |
| 5. 标签核验 + 筛选 | `run_verify.py`（多组）/ `verify.py`（单组） | 见第 5 节；默认按 CLLM 筛。同时写抽检表和质量报告 | Mac，CPU | 否 |
| 6. 人工抽检 | `spotcheck_50.csv` | 按标签分层抽 50 条，人工在 `verdict` 列填 ok / wrong_label / unrealistic / duplicate | 人工 | — |
| 7. 质量报告 | `quality_report.py`（`run_verify.py` 自动调用） | 汇总各层结果和警示；抽检填完后再跑一次刷新 | Mac，CPU | 否 |
| 8. 训练文件 | `build_train.py --add verified.jsonl --name <名字>` | 基础训练集 + 核验后的样本，固定 seed 打乱；同时检查字段约束、格式、与 val/test 去重、可区分性 AUC | Mac 或登录节点，CPU | 传到集群要确认 |
| 8'. 随机对照（可选） | `verify.py control` | 按筛选器删掉的数量和标签比例**随机**删，用来区分"删对了"和"只是加得少" | Mac，CPU | 否 |
| 9. 重训 | `pbs/train.pbs.template` | 每组都**从基座**重训，配方与基线完全相同 | 2 × B200 | **是（提交作业）** |
| 10. 选 checkpoint + 打分 | `pbs/select_and_score.pbs.template` | val_sub 选 checkpoint，打 val + test | 1 × B200 | **是（提交作业）** |
| 11. 对比 | `report.py [--baseline C0]` | 配对 bootstrap（按共享最新交易聚类），五个指标的区间；失败簇区域 | 登录节点，CPU | 是（在集群上写新目录） |

所有脚本都**拒绝覆盖**已有输出（换一个输出目录即可）；`quality_report.md` 是派生文件，可以重新生成。

## 4. 生成方法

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

## 5. 核验方法

| 层 | 方法 | 回答的问题 | 代码 | 默认 | Stage 1 证据 |
|---|---|---|---|---|---|
| B 规则 | 领域约束 | 字段是否自洽 | `qc.py` | 必选 | 所有组 100% 通过，但抓不到标签问题 |
| F 评审 | LLM 真实性评审 | 像不像真实地址 | `judge.py` | LLM 生成时必选 | 阈值用 300 条真实样本校准（真实通过率约 90%）；**只评真实性，不评标签**——直接让 LLM 判标签会拒掉几乎所有样本 |
| A 保真度 | 可区分性 AUC（C2ST） | 合成和真实能否被分开 | `qc.discriminability_auc` | 必选 | M3 0.99、M2 0.91–0.94、C1 0.83；> 0.9 报警 |
| D 标签 | **CLLM**（ICML 2024） | 标签是否与真实数据规律冲突 | `verify.py`（cllm） | **默认筛选器** | 唯一在 Elephant 上验证过有效：M2 筛掉 576 条（526 条 illicit）后 +0.093 |
| D 标签 | Confident Learning / cleanlab（JAIR 2021） | 样本外概率下最可能标错的样本 | `verify.py`（cleanlab） | 可选，第二意见 | 标出比例最低（1–7%），排序与下游变化最一致（ρ = −0.8，5 组，不显著） |
| D 标签 | AUM（NeurIPS 2020） | 真实 + 合成混训时是否冲突 | `verify.py`（aum） | 可选 | 标出比例最高（19–44%）；把真实 C2 中约 3/4 的 illicit 判为"标错"，过于激进；结果随参照样本的随机抽取略有波动（±1–2 个百分点） |
| D 标签 | Data-IQ（NeurIPS 2022，经 H-CAT） | easy / ambiguous / hard | `verify.py`（dataiq） | 可选 | 与 AUM 最一致（同一 MLP） |
| 人工 | 人工抽检 | 最后一道把关 | `spotcheck.py` | 必选 | 抽检表已生成，**待人工完成**；通过标准：ok ≥ 90% |
| E 效用 | 下游 A/B | 加进训练后有没有帮助 | PBS + `report.py` | 必选 | 唯一的最终标准；val_sub 预测不了 test，要看 test + 随机对照 + 多 seed |

**CLLM 用法要点**
- 参考模型：XGBoost（100 棵树），**只用真实数据**（训练行 + 诊断池）训练，5 折交叉拟合（按 id 哈希分折）；合成样本跟随其种子所在的折，由没见过该种子的模型打分。
- **参考模型不能是被修复的模型（C0）**：C0 本来就判错了这些样本，会把目标失败全部筛掉。
- 指标：各提升轮次上给定标签的平均概率（置信度）和 mean p(1−p)（偶然不确定性）；两者都 ≤ 0.2 判为 hard 并删除（官方 `get_groups` 默认）。我们的实现与官方 `Curator` 数值一致（单元测试）。
- 局限：这类方法分不清"标错"和"真的难但标签对"；必须由下游 A/B 把关。
- 局限（C1 / M1）：SMOTE 样本按**种子**所在的折打分，它的插值**伙伴**可能在参考模型的训练折里，所以 SMOTE 样本看起来会比完全无泄漏时略"容易"。LLM 组和 C2 不受影响。

**人工抽检怎么填**
- 打开 `spotcheck_50.csv`（Excel / Numbers 都可以）。每行有：标签、来源、**与种子相比改了哪些特征（旧值 → 新值）**、几个关键特征、评审分、CLLM 分组。完整的 55 个特征在同名 `.jsonl` 里。
- 在 `verdict` 列填 `ok` / `wrong_label` / `unrealistic` / `duplicate` 之一，`note` 列可写备注。填别的字会在质量报告里列为"无法识别"，不算完成。
- 填完后重新运行 `quality_report.py`（见第 6 节）刷新报告。**抽检表不会被任何脚本覆盖**；想重新抽样，先把旧表移走。

## 6. 命令示例（地址特征，Stage 1 路径）

```bash
# 1 诊断（预测文件是 parquet 时需要 pyarrow；也可以给 .csv）
python diagnose.py --pool_rows pool.jsonl --pool_scores C0_pool.parquet --val_scores C0_val.parquet --out diag
# 2 弱点归类（--no_llm：只聚类，不调 API）
python cluster.py --failures diag/failures.jsonl --ok diag/ok_sample.jsonl --out diag/clusters.json
# 3 能不能学（生成前）
python verify.py learnability --train_rows train_sub40k.jsonl --pool_rows pool.jsonl --failures diag/failures.jsonl \
  --clusters diag/clusters.json --out diag/learnability.json
# 4 生成（LLM 需要 ~/.config/rsi/api_keys.env；M3 会沿用 arms/M3/clusters.json，没有就自己聚类）
python run_gen_nonllm.py --train train_sub40k.jsonl --failures diag/failures.jsonl --out arms --n 2000 --arms C1,M1,C2
python run_gen_llm.py --failures diag/failures.jsonl --ok diag/ok_sample.jsonl --out arms --n 2000 --arms M2,M3 --keep_threshold 5
python topup_llm.py --arm_dir arms/M2 --mode M2 --kind FP --n 109 --failures diag/failures.jsonl --keep_threshold 5   # 数量不足时
# 5–7 核验 + learnability + 抽检表 + 质量报告（--qc_dir / --comparison 可选，有就写进报告）
python run_verify.py --train_rows train_sub40k.jsonl --pool_rows pool.jsonl --arms_dir arms \
  --arms C1:synthetic,M1:synthetic,C2:synthetic,M2:synthetic_full,M3:synthetic_full \
  --methods cllm,cleanlab,aum,dataiq --filter cllm --failures diag/failures.jsonl --clusters arms/M3/clusters.json --out verified
# 7 人工填完 spotcheck_50.csv 之后刷新质量报告
python quality_report.py --arm M2 --arm_dir arms/M2 --verify_dir verified/M2 --qc json_v2/train_M2cllm/qc_report.json \
  --judge_threshold arms/judge_threshold.json --spotcheck verified/M2/spotcheck_50.jsonl \
  --learnability verified/learnability.json --out verified/M2/quality_report.md
# 8 用核验后的数据拼训练文件（data_dir 里要有 val.jsonl 和 test.jsonl，用来查泄漏）
python build_train.py --base train_sub40k.jsonl --data_dir addr_json_noul --add verified/M2/verified.jsonl --name M2cllm \
  --pool_ok diag/ok_sample.jsonl --failures diag/failures.jsonl --out json_v2
#   不筛选、直接用某组的原始输出（Stage 1 的用法，仍然可用）：
python build_train.py --base train_sub40k.jsonl --data_dir addr_json_noul --arms_dir arms --arms C1,M1,C2 \
  --pool_ok diag/ok_sample.jsonl --failures diag/failures.jsonl --out json_v2 --n 2000
# 8' 随机删除对照（只生成数据）
python verify.py control --rows arms/M2/synthetic_full.jsonl --removed verified/M2/removed_ids.txt --out verified/M2
# 9–10 重训、选 checkpoint + 打分：见 pbs/README.md（提交前先确认，项目号 __PROJECT__）
# 11 对比（登录节点；--baseline 默认 C0）
python report.py --res results/elephant --runs C0=...,M2=...,M2cllm=... --test_rows test.jsonl --clusters arms/M3/clusters.json \
  --per_sample per_sample.csv.gz --out report
```

依赖见 `requirements.txt`：numpy、scikit-learn、xgboost、requests、pandas；cleanlab 可选；AUM / Data-IQ 另需 torch、`aum` 和 `rsi/third_party/H-CAT`；CLLM 官方代码在 `rsi/third_party/CLLM`（只用于测试对照）。SMOTE 是自己实现的，不需要 imbalanced-learn。

## 7. 一次运行的成本（Stage 1 实测）

| 项目 | 成本 |
|---|---|
| 给诊断池打分 | 1 个作业，1 × B200，walltime 上限 1.5 小时 |
| 每组重训 + 选 checkpoint + 打分 | 两个作业合计约 **2.4 GPU 小时**；保留全部 checkpoint 约 **106G**（全参数每个 checkpoint 18G） |
| Stage 1 全部 | 约 17.9 GPU 小时（5 组 + M2cllm + 打分） |
| LLM 调用 | Stage 1 全部（M2、M3 各 2,000 条的生成和评审，含补足、阈值校准和调试）合计约 **$75**；C1 / M1 / C2 不花钱 |
| 核验（CLLM） | Mac 上 CPU：约 17 万条真实数据的参考模型不到 1 分钟 |

## 8. 常见故障

| 现象 | 原因 | 处理 |
|---|---|---|
| `... not overwriting` | 所有脚本都不覆盖已有输出 | 换一个 `--out`；不要删旧结果。`run_verify.py --overwrite` 只重算核验文件，抽检表仍保留 |
| `--filter X is not among --methods` | 筛选用的方法没有在 `--methods` 里 | 把它加进 `--methods`，或 `--filter ''` 不筛 |
| macOS 上核验卡住不动 | XGBoost 和 torch 在同一进程里先后使用会死锁 | 多组核验用 `run_verify.py`（它先跑完所有 XGBoost 方法再跑 torch）；不要自己在循环里调 `verify_arm` |
| LLM 组条数不够（`FN_short` / `FP_short`） | 输出 token 上限或费用上限（`RSI_MAX_ANTHROPIC_OUT_TOKENS`）触发，或调用失败 | 用 `topup_llm.py` 只补缺的那一类；之后用 `synthetic_full.jsonl` |
| 大量 `call_errors` | 单次调用的 `max_tokens` 小于实际输出长度 | 按实测输出长度设上限后用 `topup_llm.py` 补 |
| `read_parquet` 报缺 pyarrow | 本地环境没有 parquet 读取库 | 在登录节点的 jev 环境跑，或把预测存成 csv |
| 质量报告写"verdict 无法识别" | 抽检表里填了四个选项之外的字 | 改成 ok / wrong_label / unrealistic / duplicate 后重跑 `quality_report.py` |
| 训练作业 `FATAL: ... rows, expected ...` | 模板里的 `__ROWS__` 和实际训练文件行数不一致 | 用 `qc_report.json` 里的 `rows` |
| `/scratch` 写不进去 | 1T 共享配额满了（2026-11-22 出现过） | `df -h /scratch`；先停下来报告，不要删任何东西 |

## 9. 规则与教训

- 每组从基座重训；真实数据始终保留；新增数量、配方、seed、选 checkpoint 规则对所有组相同；test 冻结。
- **生成 illicit 是风险最大的环节**：四种核验方法都把大量新增 illicit 判为可疑，licit 都 ≤ 16%。
- **生成器会把模糊的失败放大成标签冲突**：CLLM hard 比例——真实失败 21% → 仿写 53% → 按模式 76%。
- 不要只看 AUPRC：Stage 1 中 C1 的 AUROC、M2cllm 的 F1 显著高于 C0，而 AUPRC 持平。
- 看失败簇区域的指标（两极化）：M2cllm 在三个 FN 簇的召回都最高。
- 工程：提交前查磁盘（全参数每个 checkpoint 18G）；token 上限按实测输出长度设。

## 10. 局限 / 待做（Stage 2）

- 只有 seed 0；M2cllm 的"随机删除同样数量"对照数据已生成（`verified/M2/control_random.jsonl`），**还没训练**；只做了地址特征，交易记录输入（txhist）未做。
- 没有"一条命令跑完全流程"的总控脚本（Skill V1 的内容）；第 0'、9、10 步要手工填模板并提交。给诊断池打分的 PBS 脚本还没有做成模板。
- LLM 评审阈值的校准（`judge.calibrate`）没有命令行入口；Stage 1 校准结果是 5（`run_gen_llm.py` 的默认值是 7，要显式传 `--keep_threshold 5`）。
- 标签核验的阈值固定（0.2 / 0.2）；可以按下游结果自动调整。
- 生成策略与核验强度的自动选择（bandit）尚未实现。

## 11. 测试

`python tests/test_skill.py`（2,000 条真实样本的 fixture；无网络、无 GPU、不调 LLM；约半分钟），共 **16 项**：
- 单元：规则在真实数据上成立、修复幂等、修复不改动真实样本、乱值能修好、行格式、SMOTE / Borderline、LLM 变体合并、**CLLM 能识别翻转标签、与官方 CLLM 数值一致**、抽检表和质量报告、learnability（按类型 / 簇 / 种子）、随机对照、`--filter` 报错、抽检表不被覆盖且能识别无效 verdict、`report.py` 五个指标的 bootstrap。
- 全流程（命令行，临时目录）：假预测 → 诊断 → 聚类 → C1 + C2 生成 → 核验 + learnability + 抽检表 + 质量报告 → 随机对照 → 用核验后的数据拼训练文件。

## 12. 版本记录

**V0.1（2026-11-23）**：相对 V0（`rsi/_snapshots/skill_v0_20261123/`）

| 文件 | 改动 |
|---|---|
| `build_train.py` | 新增 `--add` / `--name`（任意文件，如 `verified.jsonl`）、`--arm_file`（如 `synthetic_full.jsonl`）、`--max_step`；`--n` 改为可选（原来写死 2,000）；"真实行不需要 `syn_` 前缀"从写死 C2 改为按 id 是否属于诊断池判断 |
| `verify.py` | 新增子命令 `learnability`（按类型 / 簇 / 各组种子）和 `control`（随机删除对照）；`--filter` 不在 `--methods` 里时给出明确报错；默认拒绝覆盖（`--overwrite`）；空选择输出 null 而不是 nan |
| `run_verify.py` | 已有的抽检表**不再被覆盖**；默认拒绝覆盖核验结果；`--failures` / `--clusters` 顺带写 `learnability.json` |
| `spotcheck.py` | 新增便于填写的 `spotcheck_50.csv`（含与种子的差异）；`verdict` 只接受四个选项，其余列为无效 |
| `quality_report.py` | 区分"评审通过"和"最终采用"；注明可区分性是筛选前算的；新增"种子 → 生成后"的 hard 比例；抽检完成后列出各 verdict 数量和 ok 比例；开头注明日期、输入、筛选方法；新增 `--learnability` |
| `report.py` | 新增 `--baseline`、`--title`；bootstrap 覆盖 AUPRC、AUROC、F1、第 43 步前 / 后，输出 `significance.csv`；预测文件可以是 csv。原有列、文件名和 AUPRC 区间的算法不变 |
| `diagnose.py` | 预测文件可以是 csv；`ok_sample.jsonl` 也纳入"不覆盖"检查；按步统计不再写死 1–29 |
| 新增 | `cluster.py`、`pbs/`（两个模板 + README）、`requirements.txt` |
| `tests/test_skill.py` | 去掉一句永远为真的断言（换成真正的检查）；9 项 → 16 项 |
| 未改动 | `featurize.py`、`qc.py`、`gen_smote.py`、`gen_llm.py`、`judge.py`、`llm.py`、`make_pool.py`、`run_gen_llm.py`、`run_gen_nonllm.py`、`topup_llm.py` |

回归检查（V0.1 代码在 Stage 1 数据上）：CLLM 对 M2 的筛选结果与原来逐字节相同（576 条）；用 `build_train.py --add verified/M2/verified.jsonl` 拼出的训练文件与集群上 M2cllm 实际训练用的文件内容相同（41,424 行，仅行的顺序不同）；`learnability` 的结果与此前一次性脚本一致（FN 20.7%、最大 FN 簇 23.6%、全部真实 illicit 8.2%）。
