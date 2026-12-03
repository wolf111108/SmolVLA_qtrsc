# π₀.₅ 的 LIBERO Goal 量化评测

使用 `lerobot/pi05_libero_finetuned_v044` 的固定版本，沿用 Phase L 的三组对照、每站点独立校准和 1% outlier 浮点旁路。π₀.₅ 从同一检查点加载策略与预处理器，读取原生的 `image`、`image2` 和 8 维状态。每个动作块预测 50 步，执行前 10 步，去噪 10 次。

| 组别 | PaliGemma 语言主干 Linear | Gemma 动作专家 Linear | 两侧 QK / PV |
|---|---|---|---|
| baseline | 原生浮点精度 | 原生浮点精度 | 原生浮点精度 |
| a8w8 | A8W8O8 | A8W8O8 | A8/B8/O8 |
| a8w4_expert | A8W8O8 | A8W4O8 | A8/B8/O8 |

语言主干与专家各 18 层，每层覆盖 Q/K/V/O 投影、gate/up/down 投影和 QK/PV。每个量化组共 252 个 Linear、72 个 MatMul、972 个标量 scale。视觉塔、视觉投影、动作投影及时间嵌入沿用检查点精度。分组查询注意力沿用 LeRobot 的 RoPE 和 KV 缓存，专家 QK/PV 的序列长度包含前缀与当前动作块。

## 运行

在仓库已有的 CUDA / LIBERO 环境中，从仓库根目录运行。依赖以 `envs/smolvla_eval_pip_freeze.txt` 锁定的 LeRobot `6adf5151`、transformers `5.5.4` 为准。需要模型、示范数据和 `google/paligemma-3b-pt-224` 分词器的下载权限或本地缓存。[LeRobot π₀.₅ 文档](https://huggingface.co/docs/lerobot/pi05)

```bash
bash experiments/2026-12-03_pi05-goal/run.sh preflight
bash experiments/2026-12-03_pi05-goal/run.sh quick
bash experiments/2026-12-03_pi05-goal/run.sh full
```

| 模式 | 每个量化组的校准 | 每组评估 | 额外统计 |
|---|---|---|---|
| quick | 1 条示范，每 32 帧采一帧 | Goal task 0 × 1 episode | 混合精度组的 P8/BG2 逐层、逐平面计数 |
| full | 8 条示范，每 4 帧采一帧 | Goal 10 个任务 × 10 episodes | 三组成功率对照和两种量化方案的算子统计 |

两种模式使用独立 scale 和输出目录。默认根目录为 `outputs/2026-12-03_pi05-goal/{quick,full}/`，可通过 `PI05_RUN_DIR` 指定新的根目录。校准种子为 42，闭环评估种子为 1000。

单阶段入口包括 `prepare`、`calibrate --arm a8w8`、`smoke --arm a8w4_expert --bg`、`eval --arm baseline` 和 `summary`。运行量化组的 smoke 或 eval 前，先完成相同组别的 calibrate。单阶段默认使用 full 目录，设置 `PI05_QUICK=1` 可切换到 quick。

## 输出

- `comparison.csv` 与 `task_success.csv` 记录总成功数、分母、逐任务成功率和相对浮点基线的百分点变化。
- `sparsity_by_component.csv` 分别汇总语言主干和专家的激活与静态权重。激活统计汇总 Linear 输入以及 QK/PV 的两个运行时操作数，扣除浮点旁路。静态权重每层计一次。
- 量化组的 `sparsity/workload.csv` 导出各站点的实际调用数、维度与平均每次调用的 MAC 数。统计总 MAC 时，Linear 取 activation 行、MatMul 取 A 行，用 MACs 乘以 calls 后求和。
- 启用 `--bg` 的评估目录包含 `bg_by_step_plane.csv` 和 `bg_by_layer_plane.csv`。统计采用 chipds RTL 的 BG2 编码和 P=8，分列记录 Linear 输入及 QK/PV 的 A、B；硬件左操作数跳过率对应 `activation` 和 `A`。
