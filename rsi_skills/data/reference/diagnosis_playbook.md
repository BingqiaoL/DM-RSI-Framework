# 诊断 → 配方

`diagnosis.md` 里的 `Findings` 是规则触发的提示，不是结论。先核对证据，再决定写什么配方。

| finding | 证据 | 先试 | 也可以 / 注意 |
|---|---|---|---|
| `unlearnable_type` | 某类型的真实失败中 CLLM hard 比例 > 30% | **不要**用合成数据针对它：`target.skip_hard_share: 0.3` | 只用 `hard` 加 CLLM 筛选；可能是标签噪声，把 id 交给数据负责人 |
| `distinct_pattern` | 某类型最突出特征的中位数和答对的行相差 > 1.5 sd（只对能学的类型触发） | `external`（LLM，M3 按模式）针对该类型；或 `hard`，设 `target.types: [该类型]` | 这是训练数据里缺的模式，生成最可能有用；Stage 1 M3 在 FN0 和两个 FP 簇上通过率高 |
| `misses_dominate` | FN 是 FP 的 3 倍以上 | `target.kinds: [FN]` | 加正类会提高误报，A/B 里要看 precision / FPR |
| `false_alarms_dominate` | FP 是 FN 的 3 倍以上 | `target.kinds: [FP]`，`hard` 或 `external`（LLM 的 FP 行） | Stage 1 生成的 licit 行标签冲突都很少（≤ 16%） |
| `confident_errors` | 高置信错误占全部错误的 30% 以上 | 先看这些类型能不能学，再针对生成 | 分数本身错了，不是阈值的问题；把 id 交给训练负责人 |
| `errors_near_threshold` | 一半以上的错误离阈值不到 0.05 | `borderline` | 这也是 Decision Policy 的问题（拒判带、二次判断），一并交过去 |
| `small_type` | 某类型的失败少于 30 个 | 交给 `hard`，或少量 `external` | 种子太少时，合成的行几乎就是复制 |
| `group_concentration` | 一半左右的失败集中在一个 step 上 | 生成前先查这个 step 是否有分布或标签变化 | A/B 里按 step 看结果 |
| `few_failures` | 失败少于 100 个 | `hard`，n 设小一些 | 结论噪声大；可以扩大诊断池 |

Elliptic 上的已知情况（Stage 1）：
- step 43 之后分布突变（暗网市场关停），test 一定要分 pre43 / post43 看；
- val 里 43% 的 illicit 在 step 32；test 里约 21% 的 illicit 不属于任何一个弱点区域，而 val 里只有 1.3%；
- FN1（只有 1–2 笔交易的 illicit）是最大的类型，真实失败中 23.6% 是 CLLM hard；LLM 生成在 FN1、FN2 上大多通不过标签核验。
