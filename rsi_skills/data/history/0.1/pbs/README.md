# PBS 模板（第 8、9 步：重训、选 checkpoint + 打分）

这两个模板是从 Stage 1 实际跑过的脚本复制出来的（`~/Desktop/jev/borealis/dg_train_json2_M2cllm_s0.pbs`、
`dg_sel_json2_M2cllm_s0.pbs`），只把组名、运行名、训练文件目录和行数换成了占位符，其余一字未改。

| 模板 | 作用 | 申请的资源（walltime 是上限） |
|---|---|---|
| `train.pbs.template` | 从基座重训一组（配方与基线 C0 相同） | 2 × B200，01:10:00 |
| `select_and_score.pbs.template` | 在 val_sub4000 上给每个 checkpoint 打分并选一个，再打 val + test | 1 × B200，01:45:00 |

Stage 1 实测每组两个作业合计约 2.4 GPU 小时。

## 用法

1. 复制模板并替换占位符：

   | 占位符 | 含义 | 例子 |
   |---|---|---|
   | `__ARM__` | 作业名后缀（保持简短） | `M2c` |
   | `__RUN__` | 运行名，不能与已有的重名 | `DG_json2_M2cllm_s0` |
   | `__TRAIN_DIR__` | `build_train.py` 输出的目录（含 `train.jsonl`） | `$E/data/onejev/dg_stage1/json_v2/train_M2cllm` |
   | `__ROWS__` | `train.jsonl` 的行数（脚本会核对） | `41424` |

2. 把训练文件传到集群（修改远端文件，**需要批准**）。
3. **提交前先确认**：资源、预计时长、磁盘。提交用 `qsub`，项目号固定为 `__PROJECT__`。
4. 训练作业结束后再提交选 checkpoint 的作业；记录完整的 Job ID。

## 注意

- **磁盘**：全参数微调每个 checkpoint 约 18G，一组保留全部 checkpoint 约 106G。`/scratch` 是 1T 的共享配额，
  提交前用 `df -h /scratch` 检查；空间不够时先停下来报告，不要删任何东西。
- 作业依赖集群上的 `elephant/borealis/env.sh`（`check_gpus`、`must_not_exist`、`save_meta`）和
  `select_and_score.sh`；这些文件不在本 Skill 里。
- 不要在登录节点上跑训练或推理；不要取消或修改别人的作业（共享账号）。
- 作业失败时不要自行重新提交，先看日志并报告。
