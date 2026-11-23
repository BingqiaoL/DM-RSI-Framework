# 配方 YAML 的键

没写的键用默认值。写了未知的键（包括 `target`、`params` 下面的键）会直接报错，避免拼错的键悄悄不起作用。

```yaml
name: 配方名                      # 出现在 archive、report 和文件名里
note: 针对哪条诊断、为什么          # 只作记录；必写
method: interp                    # hard | noise | interp | smote | borderline | external（见 methods.md）
n: 1000                           # 想要的条数（过滤前）；hard 最多等于失败数
target:                           # 只对 hard / noise / interp 起作用
  kinds: [FN, FP]                 # 针对漏判（FN，生成正类）和/或误报（FP，生成负类）
  types: []                       # 只针对这些弱点类型，例如 [FN0, FN2]；空 = 所选 kinds 的全部类型
  alloc: size                     # size：按类型大小分配 n | uniform：平均分配
  skip_hard_share: null           # 例如 0.3：跳过真实失败里 CLLM hard 比例 > 0.3 的类型（诊断里的 unlearnable_type）
params:
  sigma: 0.1                      # noise：高斯噪声的标准差（标准化空间）
  frac: 0.3                       # noise：每行被扰动的特征比例（至少 1 个）
  lam_max: 0.5                    # interp：从种子走向同标签近邻的最大比例（0 = 种子本身，1 = 近邻）
  k: 5                            # interp / smote / borderline：近邻数
  label: 1                        # smote / borderline：过采样哪个标签
  external: null                  # external：生成好的行（jsonl，schema 格式；可带 _seed_id、_type）
filter: null                      # null = 运行配置的 quality.filter；或者一个列表，例如 [rules, dedup, cllm]
seed: 0
```

- 生成顺序：选种子（真实失败或训练行）→ 生成 → `repair`（修复约束）→ `check`（规则）；不过的丢弃重采样，次数记进 `stats.json` → 质量检查 → 过滤。
- 每条生成的行在 `provenance.jsonl` 里都有 `seed_id`（以及 interp / smote 的 `partner_id`）和 `type`。CLLM 用种子所在的折给它打分，避免泄漏。
- hash：除 `name`、`note`、`parent` 外的全部内容；`external` 的文件内容（md5）也算在内。同一个配方不会生成两次。
- `smote`、`borderline` 不针对失败，所以不能设置 `target.types`、`target.kinds`。
