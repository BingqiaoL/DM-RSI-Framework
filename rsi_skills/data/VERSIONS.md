# 版本

| 版本 | 日期 | 代码 | 内容 |
|---|---|---|---|
| 0.0（Stage 1 V0） | 2026-11-22 | `history/0.0/` | Elliptic 专用的一组脚本：诊断、M3 聚类、5 种生成（C1 SMOTE、M1 Borderline、C2 真实失败、M2 LLM2LLM 式仿写、M3 PaDA 式按模式生成）、规则 QC、LLM 评审、4 种标签核验（CLLM / cleanlab / AUM / Data-IQ）、抽检表、质量报告、拼训练文件、test 对比。Stage 1 的全部结果都由这一版产生 |
| 0.1（V0.1） | 2026-11-23 | `history/0.1/` | 不改算法和默认行为，Stage 1 的数字能原样复现。改动：CLLM 设为默认筛选器；新增 learnability（生成前先看能不能学）和随机删除对照；`build_train --add`；所有脚本拒绝覆盖；新增 `cluster.py` 和 PBS 模板；测试 9 → 16 项 |
| 0.2 | 2026-11-23 | `history/0.2/` | 通用版：任务相关的内容都移到一个 JSON 配置（schema）里，可用于任何表格二分类。方法换成通用的 hard / noise / interp / smote / borderline / external；新增距离检查、合成副本检查；单步脚本加上 `run.py`；测试 12 项 |
| 0.3 | 2026-11-23 | `history/0.3/` | **按 Decision Policy Skill 的结构重写**：Python 包加 `python -m dgen` 子命令（check → diagnose → generate → build → compare → final-test → record → report）；YAML 运行配置和配方；配方带 `note:`，按 hash 去重；`archive.jsonl` 只追加；诊断给出 findings，对应 `reference/diagnosis_playbook.md`；test 在代码里锁住，`final-test` 每个 run 只能跑一次；`skip_hard_share` 把"先看能不能学"写进配方；pytest 21 项 |

| **0.4** | 2026-11-23 | `dgen/` | **方法只保留 Stage 1 跑过的**：`hard`（C2）、`smote`（C1）、`borderline`（M1）、`external`（M2 / M3，LLM）；去掉 0.2 起新增、没在 Elephant 上验证过的 `noise`、`interp`。`external` 新增 `params.provenance`（直接读 Stage 1 的 `provenance.jsonl` 取 `seed_id`）、按种子查弱点类型、`skip_hard_share` 对 external 也生效；新文档 `reference/external_llm.md`。去掉 `sigma`、`frac`、`lam_max` 三个键，所以 0.3 的配方 hash 会变。0.3 快照在 `history/0.3/`；pytest 20 项 |

## 0.0 / 0.1 在 Elliptic++ × Elephant-1 上的结果（test，Stage 1）

基线 C0 = `EL_full_lr5e6_sub40k_s0`：AUPRC 0.452，AUROC 0.828，F1 0.445。每组新增 2,000 条（M2cllm 1,424 条），都从基座重训，seed 0。

| 组 | 方法 | 训练前是否过 CLLM | AUPRC | 相对 C0 [95% CI] |
|---|---|---|---|---|
| C1 | SMOTE | 否 | 0.473 | +0.021 [−0.037, +0.066]；AUROC +0.047 显著 |
| M1 | Borderline-SMOTE | 否 | 0.416 | −0.035 [−0.081, +0.012] |
| C2 | 真实失败（hard） | 否 | 0.347 | **−0.104** [−0.155, −0.048] |
| M2 | LLM2LLM 式仿写 | 否 | 0.363 | **−0.088** [−0.133, −0.034] |
| M2cllm | M2 + CLLM 筛选 | **是** | 0.456 | +0.005 [−0.043, +0.052]；F1 +0.051 显著；相对 M2 **+0.093** [+0.062, +0.128] |
| M3 | PaDA 式按模式生成 | 否 | 0.409 | −0.043 [−0.084, +0.000] |

读法：
- 不筛就加进训练的组，大多变差或持平；CLLM 筛选是唯一在 Elephant 上验证过有效的一步。
- 0.3 默认一律过 CLLM。C1、M1、C2、M3 经过筛选后的效果目前还没有测，这是 Stage 2 的内容（M3cllm 等）。

## 加一个新版本

1. 把当前的 `dgen/`、`SKILL.md`、`configs/`、`reference/`、`tests/` 复制到 `history/0.<N>/`，作为快照。
2. 把 `dgen/__init__.py` 的 `__version__` 和 `pyproject.toml` 的 `version` 加一，并在上表加一行。
3. 旧配方的行为和 hash 保持不变。新键要有默认值，而且默认值等于旧行为。
4. 用上一版的配置和配方重跑一遍，核对 `quality_summary.json` 和 hash 都没变；`pytest -q` 全部通过。
