# Phase Q · 一个真实 episode 的逐层 BG 稀疏度与 GEMM 回放

用 LIBERO Goal task 0、seed 1000 跑完一个闭环 episode。VLM 和 Action Expert 各统计 16 个 block，每个 block 的 `q_proj/k_proj/v_proj/o_proj/qk/pv/gate_proj/up_proj/down_proj` 各有 g0–g3 四个 digit 平面，共 1,152 个左操作数统计点。统计覆盖全部 action chunk、attention head 和每个 chunk 的十个去噪步。配置沿用 Phase O 的 checkpoint 和 1% outlier 量化；VLM Linear 为 A8W8O8，Expert Linear 为 A8W4O8，两侧的 QK/PV 均为 A8B8O8。范围为语言主干和动作专家的 GEMM。

> **状态：done（2026-12-01）**。单 episode 已跑通（成功率 100%，`completed.json = PASS`）。
> 结果、结论与 9 张跨层折线图见 [`docs/results.md`](docs/results.md)，过程与环境见
> [`docs/logs.md`](docs/logs.md)，完整设置见 [`docs/experiment_setup.md`](docs/experiment_setup.md)。
> 输出目录已移动到 chipds 仓库:
> `/home/lfwang/lrn/chipds/data/2026-12-01_phaseQ_block-bg/`（原 `outputs/` 位置已空）。
>
> 实测要点：Expert 可省 **44.13%** digit 发射（`soft16_w4`，`pv` 占其中 35.7%）；
> 跨层稳定性假设不成立（Expert 16/36、VLM 11/36 项通过），但 g0/g1 低稀疏平面高度稳定；
> VLM 第 1 层是唯一孤立离群层。样本取 Expert block 6 / VLM block 10。

## 执行

在仓库根目录激活原有的 `smolvla_eval` CUDA / LeRobot / LIBERO 环境。评测仅运行一个 episode。默认复用 Phase L 的尺度，逐项核验 864 个 scale；缺少这套校准产物时先用 8 条 demonstration 校准。已有校准结果位于其他目录时传 `--reuse-from <Phase L 输出根目录>`。

```bash
exp=experiments/2026-12-01_phaseQ_block-bg
out=outputs/2026-12-01_phaseQ_block-bg          # 新运行请换新的目录名
bash "$exp/scripts/run.sh" --preflight
bash "$exp/scripts/run.sh" --output-dir "$out" --tolerance-pp 5
cat "$out/summary.md"
```

跨层折线图（一算子一图，2×2 平面，Expert/VLM 双折线）：

```bash
python "$exp/scripts/plot_cross_layer.py" \
  --data-dir /home/lfwang/lrn/chipds/data/2026-12-01_phaseQ_block-bg \
  --out-dir  "$exp/docs/figures"
```

每次选择新输出目录。第一次 action chunk 会在 `first_chunk/` 暂存各层的候选操作数，需为全模型的普通整数权重和该次输出预留磁盘空间。选层完成后只保留 18 组。实验成功的标记为 `completed.json`。即使任务轨迹未完成机器人目标，已覆盖的完整 episode 仍是有效观测，任务成功与否见 `eval/eval_info.json`。

## 读数与选层

| 文件 | 读数 |
| --- | --- |
| `summary.md`、`issue_budget.csv` | 看整个 Expert 在这条轨迹上能省多少发射。筛选 `component=expert, operator=ALL, plane=ALL`。每次调用按实际输出通道块数 ⌈N/256⌉ 加权。分子为可省发射，分母为逐平面稠密发射。`logical` 按原 GEMM 计一次，`soft16_w4` 对 W8/B8 的两个 W4 pass 分别计数。表中也按算子及平面给出贡献。 |
| `by_layer_plane.csv` | 每层、每算子、每操作数角色、每平面的整数计数与比率。以 `normal_pack_zero_rate` 读当前硬件可跳过比例。Linear 取 `role=activation`，QK/PV 取 `role=A`。 |
| `by_step_plane.csv` | 保留模块 ID、prefill/denoise、去噪步、attention kind、角色及平面。相同条件下先累计计数再求比率。QK/PV 的动态 B 侧另行统计，仅供分析。 |
| `cross_layer.csv` | 每个组件 × 算子 × 平面的 16 层最小值、中位数、最大值、极差及极值层号。查看 Expert `gate_proj` 的四行就能区分“各层都低”和“跨层相近但绝对值高”。 |
| `selection.json` | 每个组件的判定、超阈值算子/平面、16 层完整排名、样本目录。 |
| `coverage.json`、`execution.json` | 检查 288 个模块、每个 Expert 去噪步及 QK/PV 两侧覆盖，记录形状、模型版本、源码指纹与校准来源。 |

P=8 表示在同一 K 位置，连续 8 个 token 的同一平面全零才可省一次发射。尾包只检查有效 token；batch、head、调用间各自分组。g0 是最低两位，g3 是最高两位。负值按 RTL 逐组取反并在 g0 加一。普通整数路径已将交给 FP 旁路的位置置零，`individual_bg_zero_rate` 和 `full_native_pack_zero_rate` 提供逐元素及全原生满包的对照。FP 旁路、非 GEMM 算子和机器人环境均在该发射预算之外。

默认每个算子/平面用 5 个百分点的**最大层间极差**作为相似标准，两个组件独立判断。一个组件的 36 项全部达标，样本放在 `samples/<组件>/`。存在超阈值项时，保留 `candidates/<组件>/` 并列出反例。两种情况下都按 36 维向量到逐维中位数的平均绝对偏差选出一个实际 block；并列时依次比较最大偏差和层号。该判定描述本 episode；跨任务稳定性需要独立轨迹。

## 交给 chipds 的数据

复制选中目录和 `manifest.json` 即可，每个算子一份 NPZ。样本来自同一个首 action chunk；VLM 取 prefill，Expert 取去噪步 0，attention 固定 batch 0 / head 0。每个 NPZ 保存实际前向的 `a_mk[M,K]`、`b_kn[K,N]`、`rhs_bits`、`bias_i32[N]`、`normal_i32[M,N]`。Linear 的 B 是本次前向已应用 outlier 掩码的权重转置，QK 的 B 是同次调用的 Kᵀ，PV 的 B 是 V。样本逐元素核对 `A @ B + bias` 等于重缩放前观测的普通路径输出。manifest 给出形状、来源、尺度、哈希，以及该样本和该层整条 episode 的四个跳过率。

下面对选出的 Expert gate 跑 dense/skip；也可将样本换成任一 NPZ。将 `--chipds` 指向已有的 `feat/v2-minimal-sparse-gemm` 工作树。对接版本为 `9ca27d5` —— 该版本之后的提交改动了 `v2_gemm_core.sv` / `v2_pe_array.sv` / `v2_row_drain.sv` / `mm_tile_frontend.sv`，而周期来自 RTL 仿真，**回放前须显式固定到对接版本**（例如 `git archive 9ca27d5 | tar -x -C /path/to/copy`）。生成输入及参考需要 NumPy，启动 RTL 需要该仓库的仿真依赖和 VCS 或 Icarus Verilog（本机 VCS：`module load synopsys/vcs/P-2019.06-SP2-9`）。

现有数据已落在 chipds 仓库，`data=` 指向它；`out` 仍取本实验在 VLA_tcs2 侧的运行目录，回放结果不写进数据目录：

```bash
exp=experiments/2026-12-01_phaseQ_block-bg
data=/home/lfwang/lrn/chipds/data/2026-12-01_phaseQ_block-bg
site=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["components"]["expert"]["directory"])' "$data/selection.json")
python "$exp/scripts/chipds_replay.py" --chipds /path/to/chipds-9ca27d5 \
  --sample "$data/$site/gate_proj.npz" --out /tmp/gate_replay --sim vcs --gbps 16
```

`summary.json` 的 `cycles` / `speedup` 给出同一输入下 dense 与 skip 的周期与加速比。回放结果目录每次需新建。

传 `--prepare-only` 可仅生成 `act.mem / weight.mem / plane.mem`、tile 坐标和发射数参考。RTL 模式调用 chipds 自身 soft16 testbench、逐平面 scoreboard 及参考模型，输出 `summary.json` 的 dense/skip 周期和 speedup。默认 P8/C256、64 路排出、128 B IA 窗口、双快照、每个输出 tile 重载权重。传 `--weight-resident` 则在同一 K 块、N 块和 W4 pass 内跨 M 块复用权重，实际复用数由 IA 半区容量与 M 块数决定。`--no-ia-window` 和 `--no-snapshot` 可做硬件对照。M/N 尾块补零，K 按最多 768 拆分；不同有效 K 长度的仿真各自冷启动，报告取周期总和。

Expert Linear 一次 signed W4 pass。VLM Linear 和全部 QK/PV 保留真实 INT8 右操作数，用两次 signed W4 回放。逐元素分解为 `lo=(B & 15)-8`、`hi=B>>4`，合并为 `A@lo + 16*(A@hi) + 8*sum(A, axis=1)`，最后加 bias。脚本先用同一组样本验证该重构与前向逐元素一致。RTL 周期覆盖操作数装载、阵列计算和排出；W8 补偿、跨 K 归并、bias、重缩放与 FP 旁路的执行时间需另外测量。
