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
bash experiments/2026-12-03_pi05-goal/run.sh phaseq
```

| 模式 | 每个量化组的校准 | 每组评估 | 额外统计 |
|---|---|---|---|
| quick | 1 条示范，每 32 帧采一帧 | Goal task 0 × 1 episode | 混合精度组的 P8/BG2 逐层、逐平面计数 |
| full | 8 条示范，每 4 帧采一帧 | Goal 10 个任务 × 10 episodes | 三组成功率对照和两种量化方案的算子统计 |
| phaseq | 8 条示范，每 4 帧采一帧，可复用匹配的 full 校准 | 仅 a8w4_expert，Goal task 0 × 1 episode | 全轨迹 BG 统计、跨层选块及 18 份配对的整数 GEMM 样本 |

quick 和 full 使用独立 scale 和输出目录。默认根目录为 `outputs/2026-12-03_pi05-goal/{quick,full}/`，可通过 `PI05_RUN_DIR` 指定新的根目录。校准种子为 42，闭环评估种子为 1000。

单阶段入口包括 `prepare`、`calibrate --arm a8w8`、`smoke --arm a8w4_expert --bg`、`eval --arm baseline` 和 `summary`。运行量化组的 smoke 或 eval 前，先完成相同组别的 calibrate。单阶段默认使用 full 目录，设置 `PI05_QUICK=1` 可切换到 quick。

## 输出

- `comparison.csv` 与 `task_success.csv` 记录总成功数、分母、逐任务成功率和相对浮点基线的百分点变化。
- `sparsity_by_component.csv` 分别汇总语言主干和专家的激活与静态权重。激活统计汇总 Linear 输入以及 QK/PV 的两个运行时操作数，扣除浮点旁路。静态权重每层计一次。
- 量化组的 `sparsity/workload.csv` 导出各站点的实际调用数、维度与平均每次调用的 MAC 数。统计总 MAC 时，Linear 取 activation 行、MatMul 取 A 行，用 MACs 乘以 calls 后求和。
- 启用 `--bg` 的评估目录包含 `bg_by_step_plane.csv` 和 `bg_by_layer_plane.csv`。统计采用 chipds RTL 的 BG2 编码和 P=8，分列记录 Linear 输入及 QK/PV 的 A、B；硬件左操作数跳过率对应 `activation` 和 `A`。

## Phase Q 稀疏统计与采样

直接运行 `run.sh phaseq` 即可独立完成校准和采样。默认检查 `full/calibrate/a8w4_expert` 的完成记录、模型版本、校准配置、源文件指纹及 scale 哈希。匹配时复制 scale；缺少可复用记录时重新校准。可用 `phaseq --fresh-calibration` 强制重新校准，或用 `phaseq --output-dir DIR` 指定新的结果目录。

默认输出为 `outputs/2026-12-03_pi05-goal/phaseq/`。`PI05_RUN_DIR` 同时改变默认结果根目录和查找 full 校准的位置。

| 输出 | 含义 |
|---|---|
| `by_step_plane.csv`、`by_layer_plane.csv` | 统计整条 episode 的所有 action chunk、两侧各 18 层、每层 9 类 GEMM。Expert 包含每个 chunk 的全部 10 个去噪步。按 Phase Q 的 P=8、C=256、BG2 四平面计算。 |
| `cross_layer.csv`、`selection.json` | 每个组件按 9 个算子 × 4 个左操作数平面的跳过率，选择距逐项中位数平均偏差最小的实际 block。默认跨层极差阈值为 5 个百分点，可通过 `--tolerance-pp` 调整。 |
| `issue_budget.csv`、`coverage.json` | 分组件、算子和平面汇总稠密与可跳过的发射数，记录实际调用形状和阶段覆盖。 |
| `samples/<组件>/` 或 `candidates/<组件>/` | 每个组件保留所选 block 的 9 个 NPZ 和 manifest。36 项极差均达标时归入 samples，其余归入 candidates。 |

统计使用完整轨迹。张量来自**首个 action chunk** 的同一次前向，语言主干取 prefill，Expert 取去噪步 0，attention 取 batch 0 / head 0。程序会先暂存各层首块张量，完成选层后保留 18 份 NPZ 并清理临时文件。

每份 NPZ 包含普通整数路径的 `a_mk`、`b_kn`、`rhs_bits`、`bias_i32` 和 `normal_i32`，逐元素核验 `A @ B + bias`。Linear 的 RHS 来自实际权重码，QK/PV 的 RHS 分别来自本次调用的 K 转置和 V。单 episode 的成功标志见 `eval/eval_info.json`。

## 状态与文档

| 模式 | 状态 |
|---|---|
| phaseq | 已完成：1 个 Goal episode 成功率 1/1；VLM 可省 digit 45.42%、Expert 55.08% |
| quick | 未运行 |
| full | 未运行 |

结论与逐算子明细见 [docs/results.md](docs/results.md)；运行过程、环境异常与处理方式见 [docs/logs.md](docs/logs.md)。

## 运行前置

- `google/paligemma-3b-pt-224` 是 gated 仓库。π₀.₅ 的预处理器按名称引用该 tokenizer，需提供 `HF_TOKEN` 或预置本地缓存。
- LIBERO 数据集需以 `HF_LEROBOT_HOME/<repo_id>` 的形式可见，仅存在于 `hub/` 下不会被 `LeRobotDatasetMetadata` 找到。
- 网络受限时用 `HF_HUB_OFFLINE=1`。检查点下载建议 `HF_HUB_DISABLE_XET=1` 配合 `hf_transfer` 分块并行——单流会被限速到约 280 KB/s。
