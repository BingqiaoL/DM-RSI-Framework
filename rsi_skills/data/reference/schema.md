# 数据 schema 的键

schema 把**任务相关的东西**集中在一个文件里，`dgen` 的其余部分只通过 `DataSpec` 访问数据。路径用点号表示，例如 `meta.y`。

```yaml
format: jsonl                    # jsonl | csv
id: id                           # 行 id 的路径
label: meta.y                    # 二分类标签（1 = 目标类）
group: meta.step                 # 可选：时间步 / 分组（诊断按组统计）
features:
  path: state.features           # 每行里一个 {特征名: 数值} 的字典
  # columns: [f1, f2, ...]       # 或者：扁平的列（csv / 扁平 jsonl）
transform: auto                  # log1p | none | auto（真实行里全部 ≥ 0 的特征用 log1p），用于距离、聚类、插值
constraints:
  integer: auto                  # 列表，或 auto（真实行里全部是整数的特征）
  nonneg: auto                   # 列表，或 auto
  bounds: {fee_rate: [0, 1]}
  clip_to_observed: true         # 修复时截到真实行的取值范围
  relations:
    - {sum: total, of: [a, b]}               # total = a + b
    - {diff: life, a: last, b: first}        # life = last - first
    - {order: [x_min, x_median, x_max]}      # x_min ≤ x_median ≤ x_max
    - {zero_if_zero: n_sent, then: [sent_total, sent_max]}
new_row: {split: train, meta.state_id: $id}  # 写在每条生成行上的字段；$id = 新 id
label_fields:                    # 随标签变化的额外字段（例如 OneJev 的 target）
  "1": {target: {"yes": 1.0, "no": 0.0}}
  "0": {target: {"yes": 0.0, "no": 1.0}}
adapter: my_adapter.py           # 可选：上面表达不了的规则，提供 repair(f) -> f 和 check(f) -> [违反的规则名]
```

- 新数据集：先用 `dgen.schema.infer(spec, rows)` 提议整数列、非负列、取值范围、"a ≤ b"关系，人工确认后写进 schema。再用 `dgen check`，确认每条规则在真实行上 100% 成立。
- 生成的行从真实种子行深拷贝而来，只换 id、特征、标签和上面这些字段，所以行的结构和真实行完全一致（`build` 会检查）。
- Elliptic 地址级：`configs/schemas/elliptic_addr.yaml` + `elliptic_addr_adapter.py`，55 个特征的规则复用 `history/0.1/` 的 `featurize.repair` 和 `qc.RULES`。
