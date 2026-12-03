# Phase Q — 一个真实 episode 的逐层 BG 稀疏度与 GEMM 采样

## 目的

在**一条真实闭环轨迹**上，统计 SmolVLA 全部 GEMM 的逐层、逐 digit 平面 BG group 稀疏率，为 `chipds` 的 dense/skip 回放选定代表性样本块，并回答两个问题：

1. **整个 Action Expert 在这条轨迹上能省多少次 BG 发射？**（发射预算，按真实调用次数与输出通道 tile 数加权）
2. **同名算子的四个 digit 平面在 16 层之间有多接近？**（跨层稳定性，决定能否用一个中间层代表平均水平）

## 环境与版本

| 项 | 值 |
|---|---|
| 代码提交 | `798bc06d9ecb5f33ca88bc98a4ded012bf81944e`（`wolf111108/SmolVLA_qtrsc` 的 `feat/hardware-timeloop-mapper`） |
| 运行环境 | conda `smolvla_eval`，torch 2.11.0 / numpy 2.2.6 / huggingface_hub 1.28.0 |
| GPU | NVIDIA RTX PRO 6000 Blackwell（96 GB），`CUDA_VISIBLE_DEVICES=0` |
| checkpoint | `lerobot/smolvla_libero@31d453f7edd78c839a8bbc39744a292686daf0de` |
| MuJoCo 渲染 | `MUJOCO_GL=egl` |
| 已知噪声 | `torchcodec` 载入失败（缺 `libavutil.so.*`，自动回退 pyav）；`torch_dtype` deprecated 警告 |

## 模型与数据

- 模型：SmolVLA = SmolVLM2-500M（VLM 16 层）+ Action Expert 16 层（宽 0.75×）。
- 数据：LIBERO **Goal task 0**，seed **1000**，**1 个完整 episode**，batch size 1，`n_action_steps=10`、`num_steps=10`。
- 校准：采用 **fresh 校准**（8 条 `HuggingFaceVLA/libero@v3.0` demonstration，stride 4，seed 42），产出 **864 个 scale**，逐项 SHA256 核验通过。

> README 原说明「已有 Phase L 校准结果时自动复用之」；本机 `outputs/2026-11-09_phaseL_int8-goal` 不存在，故走 fresh 校准路径。量化协议与 Phase L 完全一致（见下），不影响可比性。

## 量化协议

| 组件 | Activation | Weight | Output |
|---|---|---|---|
| VLM Linear | INT8 | **INT8** | INT8 |
| Expert Linear | INT8 | **INT4** | INT8 |
| VLM / Expert QK、PV | INT8 | INT8 | INT8 |

- `method = outlier`，`outlier_ratio = 0.01`（超阈值元素走浮点旁路，不参与量化路径）
- `quantize_matmul = true`，scale 粒度 `per_site`，权重 `per_tensor`
- Vision / connector **关闭**
- 覆盖站点：**288 个模块**（`linear` 224 + `matmul` 64），即 VLM 112+32、Expert 112+32

## 统计协议（BG）

- 编码：`rtl_bipolar_lsb_compensated`，`storage_bits = 8`，激活组 `2 bit`，权重组 `2/4 bit`
- `P = 8`：同一 K 位置、同一 digit 平面上，连续 8 个 token 全零才可省一次发射
- `C = 256`（发射按输出通道 tile 计），尾包只检查有效 token
- 负数按 RTL 逐组取反并在 g0 加一；普通整数路径已将交给 FP 旁路的位置置零
- 主指标：**`normal_pack_zero_rate`**（当前硬件可跳过比例）；Linear 取 `role=activation`，QK/PV 取 `role=A`

## 实验变量与分组

本实验为**单组测量**，无对照变量。两个组件各自独立做跨层判定：

| 组件 | 统计覆盖 |
|---|---|
| VLM | 16 层 × {q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj, qk, pv} × 4 平面，prefill / flow_step = −1 |
| Expert | 同上 16 层 × 9 算子 × 4 平面，denoise / flow_step = 0…9 |

合计 **1152 个左操作数逐平面统计点**（2 组件 × 16 层 × 9 算子 × 4 平面）。

**选层规则**（`block_profile.compare_layers`）：

1. 每个「算子 × 平面」在 16 层上算 min / median / max / 极差；
2. 极差 ≤ **5 pp**（`--tolerance-pp`）视为跨层相似；一个组件 36 项全部达标才标记 `hypothesis_supported = true`，样本放 `samples/`，否则放 `candidates/` 并列出反例；
3. 按 **36 维向量到逐维中位数的平均绝对偏差**选出一个实际 block，并列时比较最大偏差再比层号。

**样本约定**：首个 action chunk；VLM 取 prefill、Expert 取去噪步 0；attention 固定 batch 0 / head 0。每个 NPZ 保存该次前向实际使用的 `a_mk[M,K]`、`b_kn[K,N]`、`rhs_bits`、`bias_i32[N]`、`normal_i32[M,N]`，并逐元素核对 `A @ B + bias` 等于重缩放前的普通路径输出。

## 运行命令

```bash
cd /home/lfwang/VLA_tcs2
conda activate smolvla_eval

exp=experiments/2026-12-01_phaseQ_block-bg
out=outputs/2026-12-01_phaseQ_block-bg
bash "$exp/scripts/run.sh" --preflight                    # CPU 配置检查
bash "$exp/scripts/run.sh" --check-env                    # CUDA / LeRobot / LIBERO
bash "$exp/scripts/run.sh" --output-dir "$out" --tolerance-pp 5
cat "$out/summary.md"
```

绘图（跨层折线图，一算子一图，四平面 + 双组件）：

```bash
python "$exp/scripts/plot_cross_layer.py" \
  --data-dir <block-profile 输出目录> \
  --out-dir  "$exp/docs/figures"
```

## 输出目录映射

> **注意**：本次运行完成后，整份输出目录已移动到 chipds 仓库，便于回放直接读取。

| 内容 | 路径 |
|---|---|
| 完整输出（CSV / JSON / 样本 / 日志） | `/home/lfwang/lrn/chipds/data/2026-12-01_phaseQ_block-bg/` |
| 运行日志 | 同上 `run.log` |
| 跨层折线图 | 本实验 `docs/figures/*.png` |
| 绘图脚本 | 本实验 `scripts/plot_cross_layer.py` |
| 原始 `outputs/` 位置 | `outputs/2026-12-01_phaseQ_block-bg/`（**已移走，现为空**） |

关键产物：

| 文件 | 内容 |
|---|---|
| `summary.md` | 两组件可省发射数与选中 block |
| `issue_budget.csv` | 按算子 / 平面拆分的稠密发射、可省发射、跳过比例（`logical` 与 `soft16_w4` 两种映射） |
| `cross_layer.csv` | 每组件 × 算子 × 平面的 16 层 min / median / max / 极差 / 极值层号 |
| `by_layer_plane.csv` | 逐层逐算子逐角色逐平面的整数计数与比率 |
| `by_step_plane.csv` | 保留模块 ID、prefill/denoise、去噪步、attention kind 的明细 |
| `selection.json` | 两组件判定、超阈值项、16 层完整排名、样本目录 |
| `coverage.json` | 288 站点 / 1936 runtime role key / 38720 次调用的覆盖断言 |
| `candidates/{expert,vlm}/` | 18 个 NPZ 样本 + `manifest.json` |

## 风险与注意

1. **本实验的稀疏率是「普通整数路径上的发射节省」**，不是周期加速比，也不是压缩率。FP 旁路、非 GEMM 算子、机器人环境都在发射预算之外。
2. **`soft16_w4` 与 `logical` 不可混用**：前者按 W8/B8 的两个 signed-W4 pass 分别计数，后者按原 GEMM 计一次。跨实验比较须统一口径。
3. **单 episode、单 task、单 seed**：结论外推范围严格限定在这条 SmolVLA 轨迹；跨任务稳定性需独立轨迹验证。
4. **样本为单个 action chunk 的单个去噪步**（Expert 步 0，attention head 0），低稀疏平面（尤其 g0）的单样本跳过率可能显著偏离整层均值，详见 `results.md`。
5. **`candidates/` 而非 `samples/`** 是预期结果：跨层相似性未通过 5 pp 门槛，样本本身已通过逐元素校验。
