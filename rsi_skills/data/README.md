# Data RSI：失败驱动的数据生成（Data Generation）

负责人：Bingqiao。agent 入口是 [`SKILL.md`](SKILL.md)，目标与交付见 [`docs/spec.md`](docs/spec.md)。

模型训练好并打完分以后，这个模块负责**训练数据**：找到模型在哪些样本上错（FN / FP），把失败归成弱点类型，针对它们生成数据，做质量检查和过滤（规则、去重 / 泄漏、距离、可区分性、CLLM 标签核验、人工抽检），拼出新的训练文件；重训和打分之后，用配对 bootstrap 对比新旧模型。不训练、不打分、不改模型，也不调用付费 API。

**当前版本：Skill 0.4（`dgen` 0.4.0）**。生成方法只用 Stage 1 跑过的 4 种：`hard`（真实失败）、`smote`、`borderline`、`external`（LLM 生成，见 [`reference/external_llm.md`](reference/external_llm.md)）。各版本的区别和 Stage 1 的实验结果见 [`VERSIONS.md`](VERSIONS.md)，旧版本代码在 `history/0.0–0.3/`。

## 开始（只需要 CPU）

```bash
cd rsi_skills/data && pip install -e '.[dev,xgb,parquet]' && pytest -q
python -m dgen check configs/demo_synthetic.yaml     # 合成数据上的完整示例，见 SKILL.md
```

## 和其他部分的接口

- 读：训练行、诊断池行（schema 见 [`reference/schema.md`](reference/schema.md)），以及分数文件 `<name>_{pool,val,test}.parquet`（列 `id, y, p[, step, post43]`），与 Decision Policy 相同。
- 写：`dgen build` 输出的 `train.jsonl`，交给 Training（onejev-harness）重训。
- test 锁住：只有 `dgen final-test --allow-test` 能读，每个 run 一次，要先经过批准。

## 目录

| 位置 | 内容 |
|---|---|
| `dgen/` | 包：`check → diagnose → generate → build → compare → final-test → record → report` |
| `configs/` | 运行配置、数据 schema（Elliptic 地址级 + 通用示例）、配方示例 |
| `reference/` | schema、配方键、方法与检查、**LLM 生成（external）**、诊断对应表、评估协议 |
| `docs/` | 目标（`spec.md`）、Stage 1 实施方案、集成 prompt |
| `experiments/elliptic_stage1/` | Stage 1 的设置和结果 |
| `history/` | 0.0（Stage 1 V0）、0.1（含 LLM 生成器）、0.2、0.3 的代码快照 |
| `../../pipelines/borealis_elephant/` | NUS Borealis 上的打分 / 训练 PBS 模板（路径和项目号是占位符） |
