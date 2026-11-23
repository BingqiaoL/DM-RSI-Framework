# 把 Data Generation RSI Skill 集成进你自己的仓库（给 Claude Code 的 prompt）

适用对象：团队里同样基于 **onejev-harness** 训练、用 **Elliptic++ benchmark**（crypto-fraud-detection）评估的成员；其他表格二分类任务也可以用，只需要另写一份 schema。
用法：在你自己仓库的根目录打开 Claude Code，把下面"Prompt"一节整段贴给它。需要你本人决定或批准的地方，它会停下来问你。

最简单的用法：拿到 `data_generation_0.<N>.zip`，在你的仓库根目录解压，再把 prompt 贴给 Claude Code。
集成后你得到：一个独立的 `rsi_skills/data/`（`dgen` 包）、一个 `.claude/skills/data-generation-rsi` 链接、Borealis 上的打分和训练模板（`pipelines/borealis_elephant/`），以及把你的模型分数和数据接到这个 Skill 上的说明。它只读行文件和分数文件，不改你的模型、训练代码或 harness。

---

## Prompt

```text
请把 Bingqiao 的 Data Generation RSI Skill 集成进当前仓库。如果我已经在仓库根目录解压了 data_generation_0.<N>.zip，
以 zip 里的 INTEGRATE_data_generation_0.<N>.md 为准，第 2 步只核对文件是否到位、
python -c "import dgen; print(dgen.__version__)" 是否等于 0.<N>.0。

背景：
- 这个 Skill 只负责"训练数据"这一层：在诊断池（同期、带标签、模型没训练过的行）上找模型的失败，归成弱点类型，
  按配方生成针对这些失败的数据，做规则 / 去重泄漏 / 距离 / 可区分性 / CLLM 标签核验和人工抽检，拼成训练文件；
  重训和打分由我自己的流程完成；然后在 val 上对比新旧模型，最后在 test 上只测一次。它不训练、不打分、不调用付费 API。
- 输入契约：行文件（schema 描述格式，Elliptic 地址级用 configs/schemas/elliptic_addr.yaml），
  分数文件 <scores_dir>/<name>_{pool,val,test}.parquet，列 id, y(0/1), p，可选 step, post43，
  格式和 crypto-fraud-detection 的 elephant/scripts/onejev_score.py 输出一致。

请按下面的步骤做，每一步做完告诉我结果：

1. 读 rsi_skills/data/{SKILL.md, VERSIONS.md, reference/*.md} 和 pipelines/borealis_elephant/README.md，
   用 3–5 句话告诉我你理解的工作流程和规则。
2. 核对文件；建链接 .claude/skills/data-generation-rsi -> ../../rsi_skills/data。如果已有同名目录或链接，先停下来问我。
   不要修改 external/ 下的 onejev-harness 或 crypto-fraud-detection 子模块。
3. 建一个只需 CPU 的环境（Python ≥ 3.9），pip install -e 'rsi_skills/data[dev,xgb,parquet]'，跑 pytest -q，应当全部通过
   （Elliptic 的真实行测试在没有 fixture 时会跳过）。在共享服务器上设 OMP_NUM_THREADS=4。
4. 找到我的数据和分数：问我训练行、诊断池行、val/test 行、分数目录和模型名。如果诊断池还没有分数，
   按 pipelines/borealis_elephant/score_pool.pbs.template 打分；提交作业前必须先问我。
5. 从 rsi_skills/data/configs/elliptic_elephant.yaml 复制一份运行配置，填入路径；先把配置给我看，
   quality、compare、accept 由我确认。不要为了让某个配方通过而修改这些键；要改就开新的 run_name。
6. 按 SKILL.md 主流程跑：check → diagnose → 读 diagnosis.md、写 3–5 句诊断 → 写 1–4 个带 note 的配方到 <out>/recipes/
   → generate → 读每个 quality_report.md。把抽检表 spotcheck.csv 交给我填。
7. 选好要训练的配方后，用 dgen build 拼训练文件，并按 pipelines/borealis_elephant/ 的模板准备训练和打分脚本。
   上传文件和每个作业的提交都要先问我；提交前检查磁盘。
8. 新模型打完分以后跑 dgen compare（val）。汇报每个配方的生成条数、保留条数、CLLM hard 比例、可区分性、抽检结果，
   以及 val 上的配对差和 CI。
9. final-test 读 test，每个 run 只能跑一次，必须先问我。在看 test 之前，把要测哪些模型写进记录，再经我批准后运行：
   python -m dgen final-test <config> --allow-test --runs ... --baseline ... --tag ...。重跑需要 --again，也要先问我。
10. 跑 dgen record 写 Learning Record，Hypothesis / Knowledge / Automation 由你起草、我审。结果记录放在
    rsi_skills/data/experiments/<实验名>/：配置、配方、README（起点、设置、结果、读法）。
    run 输出（arms、训练文件、分数、checkpoint）一律不进 git。git push 之前先问我。

规则：
- 不读 test，除非是我批准的 final-test。不手改 archive.jsonl、diagnosis/、arms/ 下的文件。
- 种子只用真实行；CLLM 参考模型只用真实数据训练，不能用被修复的模型。
- 模型本身的问题（分布突变、某段时间的高置信错误）不一定能靠加数据修；阈值和拒判的问题交给 Decision Policy 负责人。
- 如果要改 dgen 代码做新版本，按 VERSIONS.md 的"加一个新版本"：先快照到 history/，再把版本号加一，
  保证旧配方的行为和 hash 不变，并用上一版的配置重跑核对。
```

---

## 给集成者的备注

- **和 Decision Policy Skill 怎么拼**：两边的分数文件格式相同。用 `dgen` 选出的新数据重训后，把新模型的 `<name>_{val,test}.parquet`
  直接交给 Decision Policy 跑一遍，就能看"新数据 + 新策略"的组合；也可以用 Decision Policy 的 `final-test --policy <旧 incumbent.yaml>`
  看旧策略能否迁移到新模型。
- **参考结果**（Elephant-1 全参数，Elliptic++ 地址级，test）：基线 AUPRC 0.452；不筛选直接加数据的组大多变差，
  M2 仿写 −0.088；同样的数据经 CLLM 筛选后 +0.005，相对未筛选 +0.093。详见 `VERSIONS.md`。
- **常见坑**：诊断池用了 val 或 test；CLLM 参考模型用了被修复的模型；只看 val 的提升就下结论；磁盘
  （全参数每组约 106G checkpoint）。
