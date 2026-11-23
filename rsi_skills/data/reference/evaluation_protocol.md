# 评估协议

## 数据角色

| 部分 | 来源 | 用途 |
|---|---|---|
| train | 模型训练用的行（Elliptic：`train_sub40k`，steps 1–29） | 拼训练文件；smote / borderline 的近邻；CLLM 参考模型 |
| pool（诊断池） | 训练期内、带标签、模型没训练过的行（Elliptic：steps 1–29 中不在 `train_sub40k` 里的 129,438 行） | 找失败、弱点归类、种子；CLLM 参考模型 |
| val | 训练期之后（Elliptic：steps 30–34） | 诊断用的阈值；`compare`（选配方） |
| test | 再之后（Elliptic：steps 35–49） | 只在 `final-test` 用一次 |

- pool 不能用 val 或 test：用了以后，val 就不能再用来比较配方。
- CLLM 参考模型只用 train + pool（真实数据）训练，按 hash(id) 分 5 折；生成的行由没见过它种子所在折的模型打分。
- test 的分数文件只能由 `final-test --allow-test` 读取（代码里锁住，有测试覆盖）。泄漏检查只用 val / test 行的特征，不读标签。

## 对比与 PASS

- 每个新模型都**从同一个基座**重训，训练配方、seed、选 checkpoint 规则和基线相同；val 和 test 用同一个 checkpoint 打分，checkpoint 只按 val 选。
- 配对 bootstrap：所有模型用同一组重抽样的行，按 step 分层（和 `eval_decisions.py` 一致），默认 1000 次，95% CI。
- 指标：AUPRC、AUROC、F1、precision、recall、Brier、ECE。F1 用每个模型自己在 val 上 F1 最高的阈值；在 val 上算 F1 时，这个阈值就是 oracle。
- PASS：主指标（默认 AUPRC）的 CI 下界 > `accept.min_lo`（默认 0）。
- 同时给出按 step 的 AUPRC、pre43 / post43（需要 `post43` 列），以及弱点区域：用 `weakness.json` 把 val / test 行分到互不重叠的区域，FN 区域看召回，FP 区域看误报率。

## 为什么 val 只用来排序

- checkpoint 本身也是在 val 上选的，所以 val 上的数字整体偏乐观。
- 配方越多，val 上最好的那个越乐观。
- Stage 1 的 8 个模型里，val 和 test 的排序 Spearman 只有 0.55–0.67；分弱点区域的收益在 val 和 test 上经常方向相反（val 区域太小，例如 FN2 只有 38 个 illicit）。
- 所以：用 val 选，用 `final-test` 下结论；能跑多 seed 时用多 seed。
