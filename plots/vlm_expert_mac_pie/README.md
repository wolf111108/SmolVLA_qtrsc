# VLM / Expert MAC 占比饼图（figdraw）

把 SmolVLA 的 **VLM（语言主干）** 与 **Expert（动作专家）** 的 dense-equivalent MAC
拆成饼图，数据全部来自已有实验产出，不手工录入任何数字。

输出目标是 [figdraw](https://github.com/) 的 `pie.standard@1.0.0` 模板，规范见仓库根
[`AGENTS.md`](../../AGENTS.md)。

---

## 1. 数据来源（唯一真源）

| 项 | 值 |
|---|---|
| 文件 | `outputs/2026-09-25_phaseK_mixed-full-libero/smoke/compute.csv` |
| 生成者 | `experiments/2026-09-25_phaseK_mixed-full-libero/scripts/compute.py` |
| 采集方式 | 对每个 `nn.Linear` / `QuantizedMatMul` 注册 forward hook，用**实际执行的张量形状**算 MAC |
| checkpoint | `lerobot/smolvla_libero`（16 层 VLM / 16 层 Expert） |
| 交叉校验 | 与同目录 `compute_summary.json` 的 `groups.{vlm,expert}.macs` **逐位相等** |

> ⚠️ **不要用 `workload.csv` 算 MAC。** 那里同一模块的 MAC 会按
> `tensor_role`（activation / output / A / B / O）重复出现，直接求和会翻数倍。
> `compute.csv` 是 role 去重后的版本（每行一个 `(module_id, phase, flow_step)`）。

### 统计口径

| 组件 | 模块数 | 每 `sample_actions()` 执行次数 |
|---|---:|---|
| VLM | 16 层 × (q,k,v,o + gate,up,down + qk,pv) = 144 | 1 次（`prefill`, `flow_step=-1`） |
| Expert | 同样 144 个模块 | **10 次**（`denoise`, `flow_step=0..9`） |

两者的总量都归一到「一次 `sample_actions()`」，因此两张饼图可以直接对比。
`compute_summary.json` 的 `generations = 16` 用于把原始累计 MAC 折算成单次调用。

---

## 2. 结果（已核对）

### VLM — 28.8021 GMAC / `sample_actions`

| 算子 | GMAC | 占比 |
|---|---:|---:|
| gate_proj | 6.9599 | 24.16% |
| up_proj | 6.9599 | 24.16% |
| down_proj | 6.9599 | 24.16% |
| q_proj | 2.6100 | 9.06% |
| o_proj | 2.6100 | 9.06% |
| k_proj | 0.8700 | 3.02% |
| v_proj | 0.8700 | 3.02% |
| qk | 0.4812 | 1.67% |
| pv | 0.4812 | 1.67% |

三块汇总：**MLP 72.49%** / Attention 投影（QKVO）24.16% / Attention MatMul 3.34%。

### Expert — 54.2945 GMAC / `sample_actions`

| 算子 | GMAC | 占比 |
|---|---:|---:|
| gate_proj | 11.7965 | 21.73% |
| up_proj | 11.7965 | 21.73% |
| down_proj | 11.7965 | 21.73% |
| q_proj | 5.5296 | 10.18% |
| o_proj | 5.5296 | 10.18% |
| k_proj | 2.3716 | 4.37% |
| v_proj | 2.3716 | 4.37% |
| qk | 1.5514 | 2.86% |
| pv | 1.5514 | 2.86% |

三块汇总：**MLP 65.18%** / Attention 投影 29.10% / Attention MatMul 5.71%。

### 一句话结论

两个组件的算力都压在 **MLP（gate/up/down）** 上（VLM 72.5% / Expert 65.2%）；
`qk` / `pv` 合计只有 3.3% / 5.7%。这与 Phase I 的视觉侧拆分（Vision MLP 54.2%）方向一致。

---

## 3. 文件结构

```text
plots/vlm_expert_mac_pie/
├── data/                                  # 由脚本生成，勿手改
│   ├── vlm_operator_macs.csv              # 9 切片
│   ├── expert_operator_macs.csv
│   ├── vlm_block_macs.csv                 # 3 切片（投影 / MLP / MatMul）
│   └── expert_block_macs.csv
├── specs/
│   ├── vlm_operator_macs.yaml
│   ├── expert_operator_macs.yaml
│   ├── vlm_block_macs.yaml
│   ├── expert_block_macs.yaml
│   └── manifest.yaml                      # figdraw build 批量入口
├── themes/
│   └── zh-paper.yaml                      # 可选中文主题
└── scripts/
    ├── aggregate_macs.py                  # compute.csv -> data/*.csv
    └── validate_specs.py                  # 离线校验（figdraw 不在本机时用）
```

CSV 同时保留 `macs`（原始整数，权威值）、`gmac`（画图用 = macs/1e9）与 `share`，
缩放过程可审计，不是隐式的。

---

## 4. 使用

```bash
export PATH=/home/lfwang/.conda/envs/figdraw/bin:$PATH
cd /home/lfwang/lrn/figdraw
```

### 重新生成数据（源数据变动时才需要）

```bash
cd ~/VLA_tcs2
python plots/vlm_expert_mac_pie/scripts/aggregate_macs.py
```

### 离线校验（本机没有 figdraw 时的替代）

```bash
python plots/vlm_expert_mac_pie/scripts/validate_specs.py
```

覆盖 `AGENTS.md` 中的硬规则：字段存在性、类别唯一、`order` 穷举、非负、总和 > 0、
每个切片都有配色、ID 为 ASCII、`theme_file` 的 `id` 与 `theme` 一致。

### 渲染

```bash
# 单张
figdraw validate ~/VLA_tcs2/plots/vlm_expert_mac_pie/specs/vlm_operator_macs.yaml
figdraw render   ~/VLA_tcs2/plots/vlm_expert_mac_pie/specs/vlm_operator_macs.yaml \
                 --output ~/VLA_tcs2/plots/vlm_expert_mac_pie/output

# 四张一起
figdraw build ~/VLA_tcs2/plots/vlm_expert_mac_pie/specs/manifest.yaml
```

产物落在 `output/<id>/`：`.pdf`（LaTeX）、`.svg`（二次编辑）、`.png`（预览）、
`manifest.json`。渲染后请按 `AGENTS.md` §10 检查是否有叠字/越界 —— `validate` 不查这些。

总览图 `output/overview_2x2.png`（四张并排）。

### 改用中文标签（可选）

`specs/*.yaml` 默认用英文标签（与仓库现有图一致，走内置 `paper@1.0.0` 的 DejaVu Sans，
零字体风险）。需要中文时，只改每个 spec 的这三处，**不要动系列 ID**：

```yaml
theme: zh-paper@1.0.0
theme_file: ../themes/zh-paper.yaml     # 相对 spec 文件所在目录
overrides:
  series:
    gate_proj: {color: '#D68942', label: 门控投影}
```

`theme_file` 里的 `id` 必须与 spec 的 `theme` 完全一致。

---

## 5. 图种选择说明

| spec | 切片数 | 用途 |
|---|---:|---|
| `*_operator_macs` | 9 | 细分到算子，配合量化位宽分配（q/k/v/o、gate/up/down、qk/pv 的敏感性结论） |
| `*_block_macs` | 3 | 论文正文用，可读性好；`qk`/`pv` 各占 1.67%/2.86% 在 9 切片图里几乎看不见 |

配色按语义分族，跨图稳定：Attention 投影＝蓝系、MLP＝橙系、Attention MatMul＝青系。
增删切片不会重新分配颜色（`AGENTS.md` §5 的可复现要求）。

---

## 6. 口径与限制

1. **dense-equivalent 算法 MAC**，不是 GPU 实际指令数，也不是稀疏硬件的工作量。
   每 MAC 记 2 FLOP。
2. **不含** bias、LayerNorm、softmax、elementwise、embedding、pixel shuffle、数据搬运，
   也不含量化统计与 outlier 旁路的额外 GEMM（见 `compute_summary.json` 的 `excluded`）。
3. **patch embedding（Conv2d）不在 Vision 统计内**，本目录只覆盖 VLM / Expert，
   因此不受此影响；但若要和 Vision 的 428.2 GFLOPs 合并比较，需先读
   `compute_summary.json` 的 `groups`。
4. **不能把饼图占比直接当加速收益**。占比只说明算力分布；实际收益取决于位宽/稀疏策略。
5. 数据采集自 `libero_goal` task0 的单次 smoke（`generations=16`）。MAC 只取决于
   模型结构与相机数量，与任务无关，所以对四个 suite 通用。
6. 与记忆中的 VSC-1 口径（`594.41 GFLOPs/sample_actions`）差异来自 scope：
   VSC-1 是 audited major-op 总量（含 Vision），本目录只取 VLM + Expert。

---

## 7. 修订记录

| 日期 | 内容 |
|---|---|
| 2026-11-09 | 建立目录；`aggregate_macs.py` 生成 4 份 CSV，与 `compute_summary.json` 逐位核对通过；4 个 pie spec + manifest + 中文主题；离线校验 4/4 PASS |
| 2026-11-09 | 首次实际出图（figdraw 0.1.0）。修正两处：①两个 `*_block_macs.yaml` 的 `label` 含 `,` 却在 flow 风格里未加引号，YAML 把它切成新键（`P@V)` → `extra_forbidden`），已加引号；②两者 `size` 由 88×70 改为 124×88，否则长标签报 `label ... exceeds canvas`（figdraw 不做自动缩放）。产物见 `output/`，总览见 `output/overview_2x2.png`。⚠️ 发现 CSV 缩放口径问题，见 §8 |

---

## 8. 待确认：CSV 的 `gmac` 缩放口径

出图时核对发现 **占比完全正确，绝对量口径需要确认**：

| 项 | 值 | 说明 |
|---|---:|---|
| 当前 `compute_summary.json` | `generations = 30` | 源数据已按 30 代累计 |
| `compute.csv` 中 VLM 原始累计 | 864,063,590,400 MAC | 与 `groups.vlm.macs` 逐位相等 |
| 包内 `vlm_operator_macs.csv` 的 `macs` 合计 | 460,833,914,880 | = 原始累计 × 16/30，即**按 16 代**累计 |
| 二者比值 | 1.875 | = 30/16，说明 `compute.csv` 在打包后被重跑过（generations 16 → 30） |
| `macs / 16` | 28.8021 GMAC | 与 §2 表格的 28.80 GMAC 一致 |
| `macs / 30` | 28.8021 GMAC | 同样一致 —— **per-call 总量与 `generations` 无关** |
| CSV 的 `gmac` 列合计 | 460.83 GMAC | = per-call × 16，与标题写的 "per sample_actions" 差 16 倍 |

结论：

1. **饼图不受影响**。`normalize: true` 只用占比，而占比在三处完全一致（§2 的百分比、CSV 的
   `share` 列、重新聚合的结果都对得上）。
2. **`gmac` 列是"16 次调用的累计量"**，不是单次调用量。标题与 §2 表格写的是单次调用
   （28.80 / 54.29 GMAC），两者口径不一致。
3. `aggregate_macs.py` 当前版本 **不除以 `generations`**，但打印语句写的是
   `"... GMAC per sample_actions"`，重跑会把 `gmac` 列变成 30 次累计（更显眼的错误）。

建议修法（未执行，待确认）：脚本读取 `compute_summary.json` 的 `generations`，
`macs` 保留原始累计值、`gmac` 改为 `macs / generations / 1e9`。这样 CSV 合计
= 28.80 / 54.29 GMAC，与标题和 §2 表格一致，且 `generations` 变化时自动跟随。
饼图产物无需重画（占比不变）。
