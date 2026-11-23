# Borealis（NUS HPC）上的 Elephant-1 训练和打分模板

`dgen` 不训练、不打分。这里是 Stage 1 在 Borealis 上实际跑过的三个 PBS 脚本，做成了模板：

| 模板 | 作用 | 资源（walltime 是上限） |
|---|---|---|
| `score_pool.pbs.template` | 用被修复的模型给诊断池打分，得到 `<name>_pool.parquet` | 1 × B200，01:30:00 |
| `train.pbs.template` | 从基座重训一组，配方和基线 C0 相同（lr 5e-6，1 epoch，seed 0，每 100 步存 checkpoint） | 2 × B200，01:10:00 |
| `select_and_score.pbs.template` | 在 val_sub4000 上给每个 checkpoint 打分并选出一个，再打 val + test | 1 × B200，01:45:00 |

- 实测每组"训练 + 选 checkpoint + 打分"约 2.4 GPU 小时；全参数每个 checkpoint 18G，一组保留全部 checkpoint 约 106G。
- 每个模板在 `check_gpus` 之后都会检查 `__SCRATCH__` 的剩余空间，少于 20G 就退出。

## 占位符

| 占位符 | 含义 | 例子 |
|---|---|---|
| `__PROJECT__` | PBS 项目号（`#PBS -P`） | 你自己的项目号 |
| `__BASE__` | 你在集群大盘上的工作目录（里面有 `elephant/`、`envs/`、`logs/`） | `/scratch/<user>/<name>` |
| `__SCRATCH__` | 检查剩余空间用的挂载点 | `/scratch/<user>` |
| `__ARM__` / `__TAG__` | 作业名后缀，保持简短 | `M2c` |
| `__RUN__` | 运行名，不能和已有的重名 | `DG2_interp_fn_s0` |
| `__TRAIN_DIR__` | `dgen build` 输出的目录，上传到集群后的路径（里面有 `train.jsonl`） | `$E/data/onejev/dg_stage2/train_interp_fn` |
| `__ROWS__` | `train.jsonl` 的行数，即 `build_report.json` 里的 `rows` | `41424` |
| `__MODEL_RUN__`、`__POOL_ROWS__`、`__NAME__`、`__OUT__` | 打诊断池时用的模型、行、分数文件名和输出目录 | 见模板里的注释 |

## 约定

- 路径和项目号都是占位符（`__BASE__`、`__SCRATCH__`、`__PROJECT__`），用前换成自己的；镜像和 `env.sh` 的相对位置沿用 Stage 1 的布局。
- 依赖集群上的 `elephant/borealis/env.sh`（`check_gpus`、`must_not_exist`、`save_meta`）、`select_and_score.sh` 和 `scripts/onejev_score.py`（crypto-fraud-detection），这些都不在本目录里。
- 上传文件、提交作业、取消作业都要先得到批准；项目号用自己的 `-P __PROJECT__`。
- 不在登录节点上跑训练或推理；共享账号，不动别人的作业和目录。
- 作业失败不要自行重交，先看日志并报告。
