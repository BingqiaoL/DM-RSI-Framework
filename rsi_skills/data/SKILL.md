---
name: data-generation-rsi
description: Use when a trained decision model's failures (FN/FP on held-out labelled rows) should be repaired with training data — diagnose the failures, group them into weakness types, generate rows aimed at them with the Stage 1 methods (real failures, SMOTE, Borderline-SMOTE, or LLM-generated rows via `external`), check and filter those rows (rules, dedup/leak, distance, discriminability, CLLM label check, human spot-check), build the training file, and compare the retrained model with the old one. 失败驱动的数据生成：诊断失败、弱点归类、生成、质量过滤、人工抽检、A/B 对比、Learning Record。
---

# Data Generation RSI（Skill 0.4，`dgen` 0.4.0）

各版本的功能、区别和实验结果见 `VERSIONS.md`，历史版本的代码在 `history/0.<N>/`。

## 概览

模型已经训练好并打过分。这个 Skill 负责**训练数据**这一层：找到模型错在哪，补一批针对这些错误的数据，核验这批数据，拼成新的训练文件，等你重训、打分以后，再对比新旧模型。

```
池上的分数 ──► 诊断：FN / FP、弱点类型（KMeans + 特征签名）、能不能学（CLLM）、findings
          ──► 配方（recipe）：方法 × 条数 × 针对哪些弱点类型 × 参数 × 筛选器
          ──► 生成 ──► 质量检查与过滤 ──► 人工抽检表 ──► 质量报告
          ──► 训练文件 ──►（你的流程：重训 + 打分）──► compare（val）──► final-test（test，一次）──► Learning Record
```

`dgen` 负责机械的事：诊断、生成、检查、过滤、拼训练文件、bootstrap 对比、归档、写报告。agent 负责判断：读诊断、写配方（每个都带 `note:`）、解释结果。

**生成方法：只用 Stage 1 跑过的 4 种**（详见 `reference/methods.md`）：

| `method` | Stage 1 | 做法 | test AUPRC 相对 C0（未过 CLLM） |
|---|---|---|---|
| `hard` | C2 | 真实失败行直接加进训练 | −0.104 |
| `smote` | C1 | SMOTE，不针对失败，作对照 | +0.021 |
| `borderline` | M1 | Borderline-SMOTE，只从边界行插值 | −0.035 |
| `external` | M2 / M3 | 接入 LLM 生成的行：M2 逐条仿写真实失败，M3 按失败簇的错误模式生成 | M2 −0.088，**M2 + CLLM 相对 M2 +0.093**；M3 −0.043 |

`external` 怎么生成、怎么接进来、要注意什么，见 **`reference/external_llm.md`**。

**不做：** 不训练、不打分（这些依赖你的模型和集群，见 `pipelines/borealis_elephant/`），不改模型和 checkpoint，不调用付费 API。用 LLM 生成时，先在外部生成（Stage 1 的生成器在 `history/0.1/`，调用前先报条数和费用、得到用户同意），再用 `method: external` 接进来走同样的检查。

## 前提

- 代码：本目录（`rsi_skills/data/`）。可以 `pip install -e .`，也可以在本目录下直接用 `python -m dgen`。依赖 numpy、pandas、scikit-learn、pyyaml；xgboost 可选（CLLM 参考模型，没有时用 sklearn），pyarrow 可选（读 parquet）。
- **数据 schema**：`configs/schemas/*.yaml`，写明字段、标签、特征和约束（键见 `reference/schema.md`）。Elliptic 地址级直接用 `elliptic_addr.yaml`。换数据集只需要写一份新的 schema。
- **行**：训练行 `train`（模型训练用的那些），诊断池 `pool`（同一时期、带标签、**模型没训练过**的行；不能用 val/test）。
- **分数**：`<scores_dir>/<model>_{pool,val,test}.parquet`（或 `.csv`），列有 `id, y, p`，可选 `step, post43`。格式和 `onejev_score.py` 一致，也和 Decision Policy Skill 一样。
- **运行配置**：从 `configs/elliptic_elephant.yaml` 复制一份，每个键都有注释。

## 主流程

1. **检查数据。** 跑 `python -m dgen check <config>`，确认行数、正例数，schema 规则在真实行上 **100%** 成立，池里每行都有分数，池和训练集没有重叠。不写任何文件；有 errors 时先修。
2. **诊断。** 跑 `python -m dgen diagnose <config>`（每个 run 只能跑一次），然后读 `<out>/diagnosis/diagnosis.md`：
   - 阈值：模型在 val 上 F1 最高的点（团队口径）。
   - FN / FP、高置信错误、离阈值很近的错误、按 step 的分布。
   - 弱点类型：FN、FP 分开做 KMeans。每类给出和"同标签但答对的行"差别最大的特征，以及真实失败里 CLLM hard 的比例。
   - findings：规则触发的提示，对应关系见 `reference/diagnosis_playbook.md`。
3. **写下诊断。** 用 3–5 句话写当前模型的问题，每条带证据（数字、类型、典型 case）。先看"能不能学"：hard 比例高的类型和相似真实行的标签冲突，对它生成只会放大冲突（Stage 1：真实 21% → 仿写 53% → 按模式生成 76%）。
4. **写配方。** 在 `<out>/recipes/` 里写 1–4 个 YAML（键见 `reference/recipe_space.md`，方法见 `reference/methods.md`，LLM 生成见 `reference/external_llm.md`）。每个都写 `note:`，说明针对哪条诊断、为什么可能有效。建议总带一个 `hard`（真实失败）作参照，合成方法应当不比它差。
5. **生成。** 跑 `python -m dgen generate <config>`。它会：
   - 对每个新配方生成、检查、过滤，输出 `verified.jsonl`、`flags.jsonl`、人工抽检表 `spotcheck.csv` 和 `quality_report.md`；
   - 内容相同的配方（hash 相同，`name` 和 `note` 不计入）只生成一次；无效的配方跳过并说明原因；
   - 全部记入 `archive.jsonl`，并重写 `report.md`。
6. **读质量报告。** 看"警示"一节：标签冲突（CLLM hard 比例）、可区分性 AUC > 0.9、筛掉一半以上、泄漏、抽检未完成。有问题就回到第 4 步改配方，不要改筛选器去迁就。
7. **人工抽检。** 在 `spotcheck.csv` 的 `verdict` 列填 ok / wrong_label / unrealistic / duplicate，ok ≥ 90% 算通过。填完跑 `python -m dgen report <config>` 刷新报告。抽检表不会被任何命令覆盖。
8. **拼训练文件。** 跑 `python -m dgen build <config> <hash> --name <名字>`。检查 id 唯一、与 val/test 无重复、行结构一致、规则通过，任何一项不过就不写文件。
9. **重训和打分（必须先问用户）。** 用你的流程（Borealis 上见 `pipelines/borealis_elephant/`）：每组都**从同一个基座**重训，配方、seed、选 checkpoint 的规则和基线完全相同，checkpoint 只按 val 选；val 和 test 用同一个 checkpoint 打分。上传文件、提交作业都要用户批准。
10. **对比（val）。** 跑 `python -m dgen compare <config> --runs base=<基线分数名>,<hash>=<新模型分数名> --baseline base --tag <tag>`。它做配对、按 step 分层的 bootstrap，给出 AUPRC / AUROC / F1 / Brier 的差和 CI，以及按 step、pre/post43、弱点区域的结果。主指标 CI 下界 > `accept.min_lo` 记为 PASS。val 用来**排序**；它偏乐观（checkpoint 也是在 val 上选的），不能用来估计提升幅度。
11. **最终测试（必须先问用户）。** 在看 test 之前，先把要测哪些模型写进记录，经用户批准后跑 `python -m dgen final-test <config> --allow-test --runs ... --baseline base --tag <tag>`。每个 run 只能跑一次，重跑需要 `--again`，也要先得到用户同意。
12. **Learning Record。** 跑 `python -m dgen record <config> <hash>`：Failure 和 Result 从文件自动填，Hypothesis、Knowledge、Automation 由 agent 写、人审。然后汇报：
    - 诊断和 findings；
    - 每个配方：生成条数、保留条数、CLLM hard 比例、可区分性、抽检结果；
    - val 和 test 上的配对差和 CI，以及 pre43 / post43；
    - 配方总数，以及还没解决的问题。

## 经验（Elliptic++ × Elephant-1，Stage 1，详见 `VERSIONS.md` 和 `experiments/elliptic_stage1/`）

- **筛选是关键。** 不筛就加进训练的 M2（LLM 仿写）test AUPRC −0.088（显著变差），CLLM 筛过后（M2cllm）相对 M2 +0.093。默认一律过 CLLM。
- **生成 illicit（正类）风险最大。** 4 种标签核验都把大量生成的 illicit 判为可疑，licit 都 ≤ 16%。
- **真实失败本身也有标签冲突。** 真实 FN 中 21% 是 CLLM hard，直接把真实失败加进训练（C2）显著变差（−0.104）。
- **val 预测不了 test。** 8 个模型 val 和 test 的排序 Spearman 只有 0.55–0.67；分弱点区域的收益在 val 和 test 上方向常常相反。结论以 test 为准，最好多 seed。
- **不只看 AUPRC。** C1 的 AUROC、M2cllm 的 F1 显著高于基线，而 AUPRC 持平。

## 规则

- **不读 test。** 诊断、生成、compare 只用池和 val。`final-test` 每个 run 一次，而且要用户批准。test 的行只在泄漏检查里用到特征，不读标签。
- **不手改** `archive.jsonl`、`diagnosis/`、`arms/<hash>/` 下的文件。要换做法就写新配方；要换诊断就开新 `run_name`。
- 种子只用真实样本，永远不从生成的样本再生成；标签跟随种子。
- CLLM 的参考模型只用真实数据训练，**不能是被修复的那个模型**，否则会把目标失败全部筛掉。
- 不为了让某个配方"通过"去改 `quality`、`compare`、`accept`。要改就开新 run，并告诉用户。
- 每组新增条数、训练配方、seed、选 checkpoint 规则对所有组相同；真实数据始终保留。
- 配方越多，val 上最好的那个越乐观。汇报时附上配方总数，结论以 `final-test` 为准。
- 模型本身的问题（例如高置信错误集中在某个时间段、分布突变）不一定能靠加数据修好。整理证据交给训练负责人；涉及阈值或拒判的问题交给 Decision Policy 负责人。
- 所有命令都拒绝覆盖已有输出。重算就换一个 `run_name` 或 `--tag`。

## 故障

| 现象 | 处理 |
|---|---|
| `check` 报 `rules fail on real rows` | schema 的约束写错了，或者数据里本来就有例外。改 schema；表达不了的规则写进 adapter |
| `pool ids are also training ids` | pool 必须是模型没训练过的行。重建 pool（Elliptic：训练期里不在 `train_sub40k` 中的行） |
| `every targeted type has a CLLM hard share above ...` | 你要针对的类型全都和真实标签冲突。换类型，或者只用 `hard`；不要放宽 `skip_hard_share` 去迁就 |
| 保留条数远少于 n | 先看 `quality_report.md` 里是哪项检查删的。CLLM 删得多说明标签冲突，换目标类型或方法 |
| 可区分性 AUC > 0.9 | 生成的行和真实行很容易分开（例如 LLM 生成的行太"典型"，Stage 1 M3 是 0.99）。换成 M2 式逐条仿写，或只用通过率高的类型 |
| external 的 `without_seed_id` > 0 | 生成行没有种子 id，CLLM 的交叉拟合会泄漏。给配方加 `params.provenance`，或在行里写 `_seed_id` |
| `split 'test' is locked` | 只有 `dgen final-test --allow-test` 能读 test，而且要先问用户 |
| `final_test.json exists` | 这个 run 已经用过一次 test。`--again` 只能在用户同意后用 |
| 读 parquet 报缺 pyarrow | 装 pyarrow，或者把分数存成 csv |
| macOS 上 CLLM 卡住 | 同一进程里先后使用 XGBoost 和 torch 会死锁；`dgen` 默认不用 torch，不要在同一进程里混用 |
