# `method: external`：LLM 生成（Stage 1 的 M2 / M3）

`dgen` 不调用任何付费 API。LLM 生成在外面完成，写成 jsonl，再用 `method: external` 接进来。接进来以后和其他方法走完全相同的流程：修复约束 → 规则 → 去重 / 泄漏 → 距离 → 可区分性 → **CLLM** → 抽检表 → 质量报告。

Stage 1 用的生成器在 `history/0.1/`（Elliptic++ 地址级专用，提示词写的是这 55 个特征）：

| 文件 | 作用 |
|---|---|
| `gen_llm.py` | M2 / M3 的生成逻辑、提示词、聚类和簇分析 |
| `judge.py` | LLM 评审（只评"像不像真的"）和阈值校准 |
| `llm.py` | 最小 API 客户端（只用 `requests`）、token 记账、费用上限 |
| `run_gen_llm.py` | 入口：一次生成 M2 和/或 M3 |
| `topup_llm.py` | 某一组因为费用上限停下、条数不够时，只补缺的那部分 |
| `cluster.py` | 只做聚类和簇分析，不生成 |

## 1. 两种做法

两种做法共用同一套机制，只有给 LLM 的"指导"不同，所以 M2 和 M3 的差别只来自指导。

**共同机制**
1. **种子永远是真实失败。** 从诊断池的真实 FN / FP 里抽，从不用生成的样本再生成（LLM2LLM 的消融结论）。
2. **标签跟随种子。** FN 种子（被判成 licit 的 illicit）生成 illicit，FP 种子生成 licit。LLM 不决定标签。
3. **只写改动。** 每次调用返回 5 个变体，每个变体是一个 JSON 对象，只写要改的 3–10 个特征的新值，其余沿用种子。合并后先 `featurize.repair`（`total_txs`、`lifetime_in_blocks` 等重新计算，min ≤ median/mean ≤ max ≤ total），再做规则 QC；和种子完全相同或重复的丢掉。
4. **另一家厂商的评审。** 生成用 Claude，评审用 OpenAI（PaDA-Agent 的做法：生成和评审分开）。评审每批 10 条，只给"真实度"打 1–10 分并附一句理由。
5. **带反馈重试。** 没通过评审的，把评审理由作为反馈放进下一轮提示，最多 3 轮。

**M2：仿写（LLM2LLM 式，逐条）**
提示里是一条真实失败和它的分数："检测器把这条记录判错了（真实标签、P(illicit)、阈值、是 FN 还是 FP），写 5 条检测器同样会判错的同类记录，改动金额、次数、时间，不要近似复制。"

**M3：按模式（PaDA-Agent 式，按簇）**
1. FN、FP 分开做 KMeans（标准化的 log 特征，k 在 2–6 里按 silhouette 选）。
2. 每个簇抽 12 条，连同"答对的同标签样本"和"另一类样本"的特征中位数一起交给 Claude，写出：
   - `analysis`：为什么会判错；
   - `pattern`：这一簇共同的错误模式；
   - `strategy`：怎样生成能教会模型的数据（改哪些特征、在什么范围）。
3. 生成时按簇大小抽一个簇，再从簇里抽一个种子；提示里放该簇的 `pattern` 和 `strategy`，加上种子。

聚类用特征而不是用分析文本的 embedding（PaDA 原文用 embedding），因为输入是表格，而且之后还要把簇套到 val / test 的行上。

## 2. 评审阈值要在真实数据上校准

第一版让评审同时打"标签是否合理"，结果评审说 Elliptic++ 地址记录的标签无法从统计量看出来，连真实种子都只给 5–6 分，90% 以上的候选被拒。所以现在只评真实度，标签由构造决定，标签核验交给 CLLM。

保留阈值的定法：取 300 条**真实**池行让评审打分，选"至少 90% 真实行能通过"的最高整数分。Stage 1 得到 **5**（`judge.calibrate`）。代码里的默认值 7 没有校准过，跑之前要先校准。

## 3. 怎么跑（Elliptic++，需要 API key，**先问用户**）

```bash
# 0. dgen 诊断之后：<out>/diagnosis/failures.jsonl（带 _diag: p, kind, thr）和 ok_sample.jsonl
# 1. 先报给用户：条数、预估调用次数和费用（见第 5 节），批准后再跑
cd rsi_skills/data/history/0.1
python run_gen_llm.py --failures <out>/diagnosis/failures.jsonl --ok <out>/diagnosis/ok_sample.jsonl \
    --out <llm_arms> --n 2000 --arms M2,M3 --keep_threshold 5
# 不够时只补缺的那一类（例如 M3 的 FP 缺 655 条）：
python topup_llm.py --arm_dir <llm_arms>/M3 --mode M3 --kind FP --n 655 \
    --failures <out>/diagnosis/failures.jsonl --keep_threshold 5
```

- API key 从 `~/.config/rsi/api_keys.env` 读（`ANTHROPIC_API_KEY`、`OPENAI_API_KEY`），从不打印，也不进 git。
- 每次调用的 token 记在 `<llm_arms>/llm_usage*.jsonl`。
- `RSI_MAX_ANTHROPIC_OUT_TOKENS`（默认 300 万输出 token，约 $45）是硬上限，到了就停。停下以后用 `topup_llm.py` 补。
- 输出：`<arm>/synthetic.jsonl`（训练行格式）、`provenance.jsonl`（`id, seed_id, seed_kind, seed_p, cluster, judge`）、`stats.json`；M3 另有 `clusters.json`。补过的组另有 `synthetic_full.jsonl` 和 `topup/provenance.jsonl`。所有脚本都拒绝覆盖已有文件。

换成别的数据集时，要改 `gen_llm.py` 里的 `SYSTEM`、`M2_PROMPT`、`M3_PROMPT`、`ANALYSIS_PROMPT` 和 `judge.py` 的 `SYSTEM`（描述字段含义和约束），以及 `featurize.repair` / `qc.check`（对应 schema 的 adapter）。机制不用改。

## 4. 接进 dgen

```yaml
name: llm_m2_imitate
note: 针对哪条诊断、为什么
method: external
n: 0                                    # external 不用 n，条数由文件决定
target: {skip_hard_share: 0.3}          # 丢掉 CLLM hard 比例 > 0.3 的弱点类型的行
params:
  external: <llm_arms>/M2/synthetic.jsonl
  provenance: <llm_arms>/M2/provenance.jsonl
```

- **`seed_id` 一定要有。** CLLM 是 5 折交叉拟合，生成行用它种子所在的折打分。没有 `seed_id` 时，生成行和它的种子可能落在不同的折里，CLLM 就会"见过答案"，筛选变松。`stats.json` 里的 `without_seed_id` 应为 0。
- `seed_id` 的来源，按顺序：行里的 `_seed_id`，然后 `params.provenance` 里同 `id` 的那一行。
- 弱点类型的来源，按顺序：行里的 `_type`，然后 provenance 的 `type`，最后是种子在本 run `weakness.json` 里所属的类型。Stage 1 的 provenance 只有 `cluster` 编号，所以用最后这条：按种子查。
- 补过的组：`external` 用 `synthetic_full.jsonl`；provenance 先把两个文件拼成一个新文件再用（`cat M3/provenance.jsonl M3/topup/provenance.jsonl > M3_provenance_full.jsonl`），不要改原文件。
- 评审分数（`judge`）和簇编号（`cluster`）会带进 `provenance.jsonl`，抽检时可以对照着看。
- 外部文件的内容（md5）算进配方的 hash：同一个文件只会接入一次，换了文件就是新配方。
- 种子不在本 run 的 `failures.jsonl` 里时（例如用的是旧 run 生成的数据），会在 provenance 里标 `seed_not_in_failures`。这种数据的诊断和本 run 对不上，最好别混用。

## 5. Stage 1 的实际情况（Elliptic++ × Elephant-1，各 2,000 条，见 `VERSIONS.md`）

| | M2 仿写 | M3 按模式 |
|---|---|---|
| 生成器 / 评审 | Claude Sonnet 5.5 / GPT-5.4-mini | 同左 |
| 第一次运行 | FN 1,208 / 1,000 够了；FP 891 → 缺 109（费用上限） | FN 够了；FP 345 → 缺 655 |
| 评审拒掉 | 176 | 125（补的那次另有 102） |
| Claude token（输入 / 输出，含补） | 0.60M / 0.87M | 0.80M / 1.83M |
| GPT token（输入 / 输出，含补） | 1.33M / 0.06M | 1.33M / 0.06M |
| 可区分性 AUC | 0.91–0.94 | **0.99**（几乎一眼能和真实行分开） |
| 生成的 FN 行里 CLLM hard 的比例（真实 FN 是 21%） | 53%（FN1 只有 40% 通过） | 76%（FN1 只有 14% 通过，FN2 只有 7%） |
| 直接加进训练（test AUPRC，相对 C0） | **−0.088** 显著变差 | −0.043 |
| CLLM 筛过后 | M2cllm：+0.005（F1 +0.051 显著），相对 M2 **+0.093** | M3cllm：Stage 2 待测 |

Stage 1 全部 API 费用约 $75（含调试和评审校准）。

**读法**
- **一定要过 CLLM。** 不筛就加进训练，LLM 生成的数据有害。
- **illicit（正类）最危险。** 4 种标签核验都把大量生成的 illicit 判为可疑，licit 都 ≤ 16%。对 FN 类型先看诊断里的 hard 比例，再用 `skip_hard_share`。
- **"按模式"不等于更好。** M3 的提示更具体，生成的行更"典型"，结果更容易被分开（AUC 0.99），标签冲突也更多。在 FN0 和两个 FP 簇上 M3 基本没问题。
- **评审只管真实度，管不了标签。** 评审通过率很高（90% 以上），但这说明不了标签对不对。

## 6. 跑之前的清单

1. 诊断已经跑完，`failures.jsonl` 是本 run 的。
2. 向用户报条数、预估调用次数和费用，得到批准。Stage 2 第一阶段的 API 上限是 $20。
3. 评审阈值已经在真实池行上校准。
4. 生成器和评审来自不同厂商。
5. 接入时 `without_seed_id` = 0；质量报告里看 CLLM hard 比例和可区分性。
6. 抽检表填完再拼训练文件。
