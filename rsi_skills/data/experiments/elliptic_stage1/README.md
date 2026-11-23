# Elliptic++ 地址级 × Elephant-1：Stage 1（Skill 0.0 / 0.1）

- **起点**：C0 = `EL_full_lr5e6_sub40k_s0`（Elephant-1 9B 全参数，lr 5e-6，1 epoch，训练子集 4 万行）。
  test AUPRC 0.452，AUROC 0.828，F1 0.445。
- **诊断**：诊断池 129,438 行（steps 1–29 中不在训练子集里的行，6,015 个 illicit）。阈值 0.3007（val 上 F1 最高）；
  FN 2,150，FP 879，高置信 FN 702；真实 FN 中 20.7% 是 CLLM hard。
  弱点类型：FN0 长寿命（300）、FN1 只有 1–2 笔交易（1,680，hard 23.6%）、FN2 金额大的短寿命（170）、
  FP0 收一笔花一笔（837）、FP1 有收有发（42）。
- **设置**：每组新增 2,000 行，从基座重训，seed 0，每 100 步存 checkpoint，按 val_sub4000 的 AUPRC 选 checkpoint；
  用 test 做对比，配对 bootstrap（按共享最新交易聚类重采样）。生成器 Claude Sonnet 5.5，评审 GPT-5.4-mini。
- **结果**：见 `../../VERSIONS.md` 的结果表。
- **读法**：
  - 不筛选就加数据有害，C2、M2 显著变差；CLLM 筛选让 M2 恢复（+0.093）。
  - val 和 test 的排序只有中等一致（Spearman 0.55–0.67）。
  - 只有 seed 0。
- **原始记录**：Bingqiao 本地的 Stage 1 记录（作业记录、各组的核验结果、对比表；不在本仓库）。
  分数、checkpoint、生成的数据都不在这里。
