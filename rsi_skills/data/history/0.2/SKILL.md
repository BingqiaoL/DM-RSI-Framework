---
name: data-generation-general
description: 通用的失败驱动数据生成 Skill（Decision Model RSI · Data Generation · Stage 1 / V0 通用版）。适用于任何表格型二分类决策模型。输入是模型预测和训练数据，先找出失败样本并做弱点归类，再用困难样本挖掘、扰动、插值、SMOTE 等通用方法补数据，经过规则、去重/泄漏、距离、可区分性、CLLM 标签核验和人工抽检，输出核验后的数据和质量报告；重训后用 A/B 对比和 RSI Learning Record 收尾。任务相关的内容只放在一个 JSON 配置（以及可选的 adapter）里。
---

# Data Generation Skill — 通用版 V0（2026-11-23）

> 和 Elliptic 专用的 V0.1（`../data_generation/`，已存档 `rsi/_archive/data_generation_skill_V0.1_20261123.zip`）的关系：
> 通用版把所有**和任务有关的东西**（字段、标签、约束、行格式）移到配置文件里，方法和流程本身不依赖具体数据集。
> V0.1 的文件一个都没改；通用版里的 Elliptic 配置会**只读调用** V0.1 的约束规则。

## 1. 什么时候用

已经有一个训练好的决策模型，以及它在"没训练过的带标签数据"上的预测，想回答三个问题：
1. 模型错在哪？
2. 补什么数据能修好？
3. 补进去的数据可不可信，加进训练后有没有用？

**适用范围**
- 表格型、二分类（label 1 = 目标类），特征是数值。
- 模型不限：Skill 只读预测文件（`id, y, p`），不碰模型本身。训练和打分由你自己的流程完成（例如 PBS 作业）。
- **还不支持**：多分类、文本或序列输入、类别型特征。类别型特征可以先编码成数值；对这种特征，插值类方法要谨慎。

## 2. 输入 / 输出（对应 Stage 1 的交付要求）

| | 内容 |
|---|---|
| **输入** | ① 训练数据 `train`；② 诊断集 `pool`：同一时期、模型**没训练过**的带标签数据；③ 模型在 `pool` 和 val 上的预测（csv/parquet：`id, y, p`）；④ 一个数据集配置 `config.json` |
| **输出** | 生成数据 `synthetic.jsonl` 和来源 `provenance.jsonl`（每条的种子、伙伴、弱点类型）；核验后的数据 `verified.jsonl`、逐条检查结果 `flags.jsonl`；人工抽检表 `spotcheck.csv`；**质量报告 `quality_report.md`**；训练文件 `train.<fmt>` 和 `build_report.json` |
| **A/B 之后** | `comparison.md`、`significance.csv`（配对 bootstrap 区间）；**RSI Learning Record**（`learning_record.py`） |

## 3. 流程

```
预测 + 训练数据
  └► 1 诊断失败 ─► 2 弱点归类 ─► 2' 能不能学 ─► 3 生成 ─► 4 质量过滤 ─► 5 人工抽检 ─► 质量报告
                                                                                    │
     Learning Record ◄── 7 A/B 对比 ◄── （你的流程：重训 + 打分） ◄── 6 拼训练文件 ◄────┘
```

| 步骤 | 脚本 | 做什么 |
|---|---|---|
| 0 配置 | `schema.py infer / check` | `infer`：从真实数据里**提议**整数列、非负列、取值范围、"a ≤ b"关系，由人确认后写进配置。`check`：每条规则在真实数据上的通过率，**必须 100%** |
| 1 诊断 | `diagnose.py` | 阈值取 val 上 F1 最高的点（也可以手动给）。输出 FN / FP、高置信错误、边界样本，以及按组（如时间步）的统计 |
| 2 弱点归类 | `weakness.py` | FN、FP 分开做 KMeans，k 按 silhouette 选。每类给出与"同标签但答对的样本"差别最大的特征，作为这一类的特征签名 |
| 2' 能不能学 | `quality.py learnability` | 用 CLLM 参考模型给**真实**失败样本打分。hard 比例高的类型说明它和相似真实样本的标签冲突，**不宜针对它生成** |
| 3 生成 | `generate.py` | 见第 4 节，一次一种方法，一次运行称为一个 arm |
| 4 质量过滤 | `quality.py` | 见第 5 节；`--checks` 决定跑哪些检查，`--filter` 决定哪些检查删样本 |
| 5 人工抽检 | `spotcheck.py` | 按标签分层抽 50 条，列出和种子相比改了什么；人工在 `verdict` 列填 ok / wrong_label / unrealistic / duplicate。ok ≥ 90% 算通过 |
| 6 训练文件 | `build_train.py` | 基础训练集加上核验后的数据，用固定 seed 打乱。检查 id 唯一、与 val/test 无重复、行结构一致、规则通过；任何一项不过就不写文件 |
| — 一条命令 | `run.py` | 1 → 6 一次跑完，可以同时跑多种方法；已有的输出直接复用、不覆盖，可以中断后续跑 |
| 7 A/B 对比 | `ab_compare.py` | 只读预测文件：AUPRC / AUROC / F1 / Brier / ECE，配对 bootstrap（可以按 cluster 列整组重采样），按组的 AUPRC，按弱点区域的召回或误报率 |
| 8 学习记录 | `learning_record.py` | Failure / Hypothesis / Action / Result / Knowledge / Automation。前两项和 Result 从文件自动填，其余留 TODO 给人写 |
| 报告 | `quality_report.py` | 汇总生成、检查、筛选、抽检、训练文件、A/B，并在开头列出警示。抽检填完后重跑即可刷新 |

## 4. 生成方法（`generate.py --method`）

| 方法 | 原理 | 是否针对失败 | 出处 / 常见叫法 | 什么时候用 |
|---|---|---|---|---|
| `hard` | **困难样本挖掘**：把诊断集里的真实失败样本直接加进训练 | 是 | hard example mining / OHEM 的数据版 | 最基础的参照：合成方法应该至少不比它差 |
| `noise` | **扰动生成**：失败样本 + 高斯噪声（标准化空间，`--sigma`，只改 `--frac` 比例的特征），再修复约束 | 是 | 数据增强 / 局部扰动 | 失败样本少、想在它附近多补一些 |
| `interp` | **定向插值**：失败样本向它的同标签近邻走一段，`lam ~ U(0, --lam_max)` | 是 | SMOTE 的定向版 | 失败处在已知样本之间的"空洞"里 |
| `smote` | SMOTE：目标类训练样本和近邻之间插值 | 否 | Chawla et al., JAIR 2002 | 不针对失败的常用对照 |
| `borderline` | Borderline-SMOTE-1：只从"近邻一半以上是另一类"的边界样本插值 | 部分 | Han et al., ICIC 2005 | 失败集中在决策边界附近时 |
| `external` | 接入外部生成器（LLM、CTGAN 等）的输出，这里只负责修复、检查和记录来源 | 由外部决定 | LLM2LLM、PaDA-Agent 一类方法从这里接入 | 需要语义化的生成时 |

共同规则：
- 种子**只用真实样本**，永远不从生成的样本再生成。
- 标签跟随种子。
- 每条都先 `repair` 再 `check`，不过的丢弃重采样，丢弃次数写进 `stats.json`。
- 预算按弱点类型的大小分配（`--alloc size`），或者平均分配（`uniform`）；也可以用 `--types` 只针对某些类型。

## 5. 质量过滤（`quality.py --checks / --filter`）

| 检查 | 回答的问题 | 默认删样本？ | 出处 |
|---|---|---|---|
| `rules` | 是否满足配置里的约束 | 是 | — |
| `dedup` | 是否和别的生成样本重复，或和 val/test 相同（泄漏），或合成方法产生了和真实样本一模一样的副本 | 是 | — |
| `distance` | 离最近的同标签真实样本有多远（以"真实样本之间的典型距离"为单位）；超过真实样本的 p99 判为"过远" | 否（可选） | 最近邻距离比（DCR 的变体） |
| `discriminability` | 分类器能否区分生成样本和真实样本（AUC，0.5 表示分不开），超过 0.9 报警 | 只报告 | C2ST（Lopez-Paz & Oquab, ICLR 2017） |
| `cllm` | 标签是否和相似真实样本的规律冲突：参考模型**只用真实数据**训练，K 折交叉拟合，hard 的删掉 | **是** | CLLM（Seedat et al., ICML 2024） |
| `cleanlab` | 在"真实 + 生成"上样本外概率意义下最可能标错的样本（需要安装 cleanlab） | 否（可选） | Confident Learning（Northcutt et al., JAIR 2021） |
| 人工抽检 | 最后一道把关 | 不自动删 | — |
| A/B | 加进训练有没有用：**唯一的最终标准** | — | — |

**两条硬规则**
- CLLM 的参考模型**不能是被修复的那个模型**。它本来就判错了这些样本，会把目标失败全部筛掉。
- 标签核验分不清"标错了"和"真的难但标签是对的"，所以最终要靠 A/B 把关。

## 6. 数据集配置（换任务只改这里）

完整写法见 `schema.py` 文件开头，下面是两个例子：
- `configs/example_tabular.json`：扁平 csv。整数和非负自动推断，有取值范围，有"和"关系（`n_total = n_in + n_out`）和"顺序"关系（`min ≤ mean ≤ max`）。
- `configs/elliptic_addr.json`：Elliptic++ 地址级，嵌套的 jsonl（`state.features`、`meta.y`）。生成行要额外写 `target` 和 `meta` 字段；55 个特征的领域规则放在 `elliptic_addr_adapter.py` 里，只读复用 V0.1 的 `featurize.repair` 和 `qc.RULES`。

约束语言支持 `integer`、`nonneg`、`bounds`、`clip_to_observed`、`sum`、`diff`、`order`、`zero_if_zero`。表达不了的规则写进 adapter：在一个 py 文件里提供 `repair(f)` 和 `check(f)` 两个函数。

**换新数据集的步骤**
1. 复制一个配置，写好 id / label / features。
2. `python schema.py infer --config C.json --rows train.jsonl`，把确认过的约束写进配置。
3. `python schema.py check ...`，确认所有规则在真实数据上 100% 成立。
4. 用玩具数据或数据的一小部分跑一遍 `run.py`。

## 7. 命令示例

```bash
# 不需要真实数据的完整演示（玩具任务：训练集中缺一种少见的正样本模式）
python examples/toy.py make --out TOY
python examples/toy.py fit --train TOY/train.csv --rows TOY/pool.csv,TOY/val.csv,TOY/test.csv --out TOY/pred_base

# 1–6 一条命令
python run.py --config configs/example_tabular.json --train TOY/train.csv --pool TOY/pool.csv \
  --pool_pred TOY/pred_base/pool.csv --val_pred TOY/pred_base/val.csv --eval TOY/val.csv,TOY/test.csv \
  --methods hard,noise,interp,smote --n 300 --out RUN

# 重训 + 打分（这里用玩具模型代替你自己的训练流程）
python examples/toy.py fit --train RUN/train/interp/train.csv --rows TOY/val.csv,TOY/test.csv --out TOY/pred_interp

# 7 A/B，8 Learning Record，刷新质量报告
python ab_compare.py --runs base=TOY/pred_base/test.csv:TOY/pred_base/val.csv,interp=TOY/pred_interp/test.csv:TOY/pred_interp/val.csv \
  --baseline base --config configs/example_tabular.json --rows TOY/test.csv --weakness RUN/diag/weakness.json --out AB
python learning_record.py --title "interp vs base" --diagnosis RUN/diag/diagnosis.json --weakness RUN/diag/weakness.json \
  --quality RUN/verified/interp/quality_summary.json --significance AB/significance.csv --out RECORD/interp.md
python quality_report.py --name interp --gen RUN/arms/interp/stats.json --quality RUN/verified/interp/quality_summary.json \
  --spotcheck RUN/verified/interp/spotcheck.csv --learnability RUN/diag/learnability.json \
  --build RUN/train/interp/build_report.json --significance AB/significance.csv --out RUN/verified/interp/quality_report.md

# 单步也可以分别运行：diagnose.py、weakness.py、quality.py learnability、generate.py、quality.py、spotcheck.py、build_train.py
```

依赖见 `requirements.txt`：numpy、pandas、scikit-learn 是必需的；xgboost 是可选的，没有时 CLLM 参考模型改用 sklearn；cleanlab、pyarrow 也是可选的。

## 8. 规则与教训（来自 Stage 1，在 Elliptic 上得到）

- 每组都从同一个基座重训；真实数据始终保留；新增条数、训练配方、seed、选 checkpoint 的规则对所有组相同；test 冻结。
- **先看能不能学，再生成。** Stage 1 中真实 FN 有 21% 被 CLLM 判为 hard。对这类失败生成，只会把标签冲突放大：仿写 53%，按模式生成 76%。
- **默认要过 CLLM。** Stage 1 里不筛就加进训练的 M2 显著变差；筛过以后（M2cllm）相对 M2 提升了 0.093。
- 不只看 AUPRC，还要看 AUROC、F1、按组、按弱点区域的指标。
- 只用 val 选方案；val 的提升幅度通常偏乐观，结论以 test 为准，并且最好多跑几个 seed。

## 9. 安全与约定

- 所有脚本都**拒绝覆盖**已有输出。只有 `quality_report.md` 是派生文件，可以重新生成；抽检表不会被覆盖。
- Skill 本身不提交作业、不调用付费 API、不删除文件。外部生成器（LLM）的费用由调用方负责。
- 只读预测文件，不读也不改模型或 checkpoint。

## 10. 测试

`python tests/test_general.py`：没有网络、GPU 或 LLM，约 20 秒，共 12 项。
- **单元测试**：约束在真实数据上成立；能修复乱值且不改动真实行；配额加起来正好等于 N；每种方法输出的行都合法、有来源、标签跟随种子；外部数据接入；能检出去重、泄漏和副本；CLLM 能识别翻转的标签；区域互不重叠；能读回抽检表；bootstrap 能检出真实提升，也不会把噪声当成提升。
- **端到端**：玩具任务从 `run.py` 跑到重训、A/B、质量报告和 Learning Record，并检查续跑和不覆盖；Elliptic 配置在 2,000 条真实样本上跑通 4 种方法，生成行的结构和真实行完全一致。

## 11. 局限 / 下一步

- 只支持二分类和数值特征。
- 弱点归类只用 KMeans 加特征签名，没有 LLM 总结；可以通过 `external` 接 LLM 生成，但归纳"错误模式"的文字说明还没有通用实现。
- 没有自动选择方法和配比（Stage 2 / Skill V1 的内容）。
- 标签核验的阈值固定为 0.2 / 0.2。
