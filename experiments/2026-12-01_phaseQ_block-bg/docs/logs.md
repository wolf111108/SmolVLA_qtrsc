# Phase Q — 运行日志

## 当前状态

**done**。单 episode 采样完成，18 组 GEMM 样本导出并通过逐元素校验；chipds RTL 回放未执行（按要求只做采样）。

## 运行日志

### 2026-12-01 · 环境检查

| 项 | 结果 |
|---|---|
| conda env | `smolvla_eval`（`/home/lfwang/.conda/envs/smolvla_eval`），Python 3.12.13 |
| torch / numpy / huggingface_hub | 2.11.0 / 2.2.6 / 1.28.0 |
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition，97887 MiB，空闲 |
| `--preflight` | PASS：block-profile BG 协议、A8W8O8 / A8W4O8、QK/PV INT8、Goal task 0 × 1 episode；P8/C256、BG2 × 4 平面、16 block × 9 GEMM、阈值 5 pp |
| `--check-env` | PASS：torch CUDA 可用，LeRobot / LIBERO 可导入 |

### 2026-12-01 · 代码同步

- `git fetch smolvla_qtrsc --prune` 得到 `e6a4513..798bc06`
- 工作区干净（仅未跟踪 `plots/`），`git pull --ff-only` 快进成功
- `HEAD = 798bc06`，与 `smolvla_qtrsc/feat/hardware-timeloop-mapper` 一致

### 2026-12-01 16:49–17:02 · 正式运行

```bash
exp=experiments/2026-12-01_phaseQ_block-bg
out=outputs/2026-12-01_phaseQ_block-bg
bash "$exp/scripts/run.sh" --output-dir "$out"
```

后台启动：`setsid nohup bash ... > /tmp/phaseq/run.log 2>&1 &`（PID 33765 → 33767）。

| 时间 | 阶段 | 说明 |
|---|---|---|
| 16:49 | 初始化 | 创建输出目录，写 `config.yaml` / `execution.json` |
| 16:49 | checkpoint | 拉取 9 个文件；加载 `lerobot/smolvla_libero@31d453f7…`；VLM 权重 489 个 tensor |
| 16:49 | 校准 | **未找到 Phase L 输出**（`outputs/2026-11-09_phaseL_int8-goal` 不存在），转 fresh 校准；采样 8 条 demonstration：episode 51 / 228 / 285 / 457 / 501 / 563 / 1309 / 1518 |
| 16:59 | 校准完成 | 864 个 scale 落盘，`scale_audit.json` 写入 |
| 16:59 | 采样 | 首个 action chunk 逐层捕获候选操作数到 `first_chunk/` |
| 17:02 | rollout | LIBERO Goal task 0，192 步，**成功率 100%**，179.5 s |
| 17:02 | 汇总 | 写 `cross_layer.csv` / `by_layer_plane.csv` / `by_step_plane.csv` / `issue_budget.csv` / `selection.json` / `coverage.json` / `summary.md`；样本改名至 `candidates/`；删除 `first_chunk/` |
| 17:02 | 完成 | `completed.json = {"status": "PASS"}` |

日志关键行：

```
[eval] overall: {'avg_sum_reward': 1.0, 'avg_max_reward': 1.0, 'pc_success': 100.0,
                 'n_episodes': 1, 'eval_s': 179.5464644432068, ...}
- expert（soft16 W4 映射）：可省 1,381,905,804 / 3,131,238,400 次 digit 发射（44.13%）。
- expert：block 6，16/36 项通过；样本见 candidates/expert/manifest.json。
- vlm（soft16 W4 映射）：可省 1,158,167,886 / 2,624,576,000 次 digit 发射（44.13%）。
- vlm：block 10，11/36 项通过；样本见 candidates/vlm/manifest.json。
```

### 2026-12-01 · 事后校验

- 18/18 样本通过 `verify_sample`（`A @ B + bias` 与 `normal_i32` 逐元素相等）
- `coverage.json`：288 站点 / 1936 runtime role key / 38720 调用，与预期集合完全一致

### 2026-12-01 · 输出目录迁移

整份输出移动到 chipds 仓库，便于回放直接读取：

```bash
mv /home/lfwang/VLA_tcs2/outputs/2026-12-01_phaseQ_block-bg \
   /home/lfwang/lrn/chipds/data/2026-12-01_phaseQ_block-bg
```

同一文件系统，`mv` 为原子 rename，瞬间完成；移动后重新校验 18/18 样本仍通过。原 `outputs/` 位置现为空。

### 2026-12-02 · 回填与绘图

- 生成 9 张跨层折线图（一算子一图，2×2 平面，Expert/VLM 双折线），存 `docs/figures/`
- 将绘图逻辑参数化为 `scripts/plot_cross_layer.py`（`--data-dir` / `--out-dir`），验证可复现同样的图
- `run.log` 与完整数据随输出目录留在 chipds 侧

## 后台任务

无遗留后台任务。运行与监视进程均已退出。

## 异常与处理

| 现象 | 判断 | 处理 |
|---|---|---|
| `torchcodec` 载入失败：`libavutil.so.56/57: cannot open shared object file` | **无害**，已知噪声；自动回退 pyav，本次未启用视频 | 忽略 |
| `torch_dtype` is deprecated 警告 | 已知噪声（transformers 版本） | 忽略 |
| README 说「已有 Phase L 校准自动复用」，但本机无该目录 | 走 fresh 校准路径，多耗一段校准时间；量化协议与 Phase L 一致 | 记录在 `experiment_setup.md` |
| `--check-env` 首次执行返回空输出 | 终端回显异常（本机偶发） | 重定向到文件后读取，正常 |
| 监视循环 `pgrep -f run.sh` 误判结束 | 脚本 `exec` 成 python，pattern 不匹配 | 改用 `kill -0 <PID>` 监视 |
| 首版绘图脚本中位数用 `sorted(...)[len//2]`，与 `cross_layer.csv` 存在微小差异 | 取错了中位数定义 | 改用 `statistics.median`，并加断言与 CSV 逐项比对 |
| 图例 `✗` 字形缺失 | Noto Sans CJK 无该码位 | 改为 ASCII `[!]` |
| chipds 版本与文档不一致（`3f25e4e` vs `9ca27d5`） | 两提交改了 4 个 RTL 文件，周期会受影响 | 未回放；记录于 `results.md` 后续事项 |

## 修订记录

- 2026-12-01：创建本文档，记录环境检查、同步、正式运行与迁移过程。
- 2026-12-02：补回填与绘图记录、异常处理明细。
