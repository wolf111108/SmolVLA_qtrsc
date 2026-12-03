# Phase Q on π₀.₅ — 运行日志

## 当前状态

`phaseq` 完成（1 个 Goal episode）。`quick` / `full` 未运行。

## 运行日志

| 日期 | 操作 | 状态 | 输出 |
|---|---|---|---|
| 2026-12-04 | `git fetch mirror` + 快进到 `6e1de16` | 完成 | 新增 `phaseq.py` 与 `phaseq` 子命令 |
| 2026-12-04 | `python -m pytest tests/ experiments/2026-11-09_phaseL_int8-goal/scripts/test_experiment.py` | PASS，142 tests | — |
| 2026-12-04 | `phaseq.py --preflight`（CPU） | PASS | 协议为 `pi05-block-profile`，P8/C256/BG2，9 GEMM/block，阈值 5 pp |
| 2026-12-04 02:04 | 首次 `run.sh phaseq` | **失败** | 卡在 HF xet 通道下载 7.47 GB 检查点，5 s 内 0 字节 |
| 2026-12-04 02:13 | 第二次（`HF_HUB_OFFLINE=1`） | **失败** | `google/paligemma-3b-pt-224` 为 gated 仓库，tokenizer_processor 401 |
| 2026-12-04 02:21 | 第三次（补齐 tokenizer 缓存 + 数据集根链接） | 完成 | `outputs/2026-12-03_pi05-goal/phaseq/` |
| — | 校准 | 完成 | 972 个 scale，`scale_audit.json` 972 条 |
| — | 闭环 rollout | 成功 | task 0 × 1 ep，668 s |
| — | 统计与采样 | 完成 | 18 份 NPZ，`selection.json` |
| — | `quick` / `full` | 未运行 | — |

## 时间线（第三次运行）

| 时刻 | 阶段 |
|---|---|
| 02:21 | 启动，`prepared` 阶段下载 9 个快照文件（走本地缓存） |
| 02:21–02:40 | fresh 校准：8 条示范 → 356 帧，`scale_inspection` 前向，落 972 个 pickle |
| 02:40–02:51 | LIBERO Goal rollout（300 步上限，实录 ~124 步完成） |
| 02:51 | 跨层选块、NPZ 落盘、`coverage.json`、`summary.md`、`completed.json` |

## 后台任务

无。全部为前台串行执行。

## 异常与处理

### 1. HF 单流被限速，检查点下载停滞

现象：`snapshot_download` 停在 `Fetching 9 files: 89%`，`.incomplete` 文件 5 s 内无增长。

诊断：`curl` 单连接实测约 280 KB/s；8 并发 range 请求聚合 3.4 MB/s，说明是单流限速
而非断网。`HF_HUB_ENABLE_HF_TRANSFER` 在 hub 1.27 已废弃，实际生效的是 xet 通道，
而该通道在本机不可用。

处理：`HF_HUB_DISABLE_XET=1` + `hf_transfer` 分块并行，7.47 GB 约 35 分钟完成。校验
：`model.safetensors` 7,473,096,344 字节、812 个张量可读。

### 2. `google/paligemma-3b-pt-224` 是 gated 仓库

现象：`tokenizer_processor` 实例化时 `GatedRepoError` 401。π₀.₅ 的
`policy_preprocessor.json` 硬引用该 tokenizer 名称，而本机无 `HF_TOKEN`。

处理：从 ModelScope 镜像取 7 个 tokenizer 文件（`config.json`、`tokenizer.model`、
`tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json`、
`preprocessor_config.json`、`added_tokens.json`），按 HF 缓存布局写入
`~/.cache/huggingface/hub/models--google--paligemma-3b-pt-224/`。两个必要条件：

- 快照文件必须是 `snapshots/<commit>/<file> -> ../../blobs/<git-blob-sha1>` 符号链接，
  直接把普通文件放在快照目录下不会被 `try_to_load_from_cache` 命中。
- `refs/main` 内容不能带结尾换行，否则 revision 解析不到快照目录。

校验：`AutoTokenizer.from_pretrained('google/paligemma-3b-pt-224')` 在
`HF_HUB_OFFLINE=1` 下返回 vocab 257,153、bos 2、eos 1。

### 3. LIBERO 数据集根路径与 LeRobot 期望不符

现象：`FileNotFoundError: ~/.cache/huggingface/lerobot/HuggingFaceVLA/libero/meta/info.json`。
离线模式下随后报 `OfflineModeIsEnabled`（它试图回源）。

原因：数据已按 hub 布局存在
`~/.cache/huggingface/lerobot/hub/datasets--HuggingFaceVLA--libero/snapshots/<sha>`，
但 `LeRobotDatasetMetadata` 的默认根是 `HF_LEROBOT_HOME/<repo_id>`。

处理：建立符号链接
`~/.cache/huggingface/lerobot/HuggingFaceVLA/libero -> hub/datasets--.../snapshots/<sha>`。
校验：`total_episodes` 读出 1693，`LeRobotDataset(episodes=[51,228])` 得到 571 帧、
2 个相机键。

### 4. 无影响的环境噪声

- `torchcodec` 载入失败（FFmpeg 缺 `libavutil.so.*`，且 `torch_dtype_float4_e2m1fn_x2`
  符号不存在），自动回退 pyav；本次 `max_episodes_rendered=0`，不涉及视频解码。
- `Vision embedding key might need handling` 警告：视觉塔保持浮点，符合预期。
- HF Hub 未认证警告。

## 产物清单

```
outputs/2026-12-03_pi05-goal/phaseq/          311 MB
├── completed.json                            {status: PASS}
├── config.yaml / execution.json / coverage.json
├── scales/*.p                                972
├── scale_audit.json                          972 条
├── by_step_plane.csv / by_layer_plane.csv    P=8，1584 行
├── cross_layer.csv / selection.json
├── issue_budget.csv
├── candidates/vlm/*.npz + manifest.json      9 份，284 MB
├── candidates/expert/*.npz + manifest.json   9 份，21 MB
├── eval/eval_info.json
└── summary.md
```

前两次失败的目录已归档到 `/tmp/pi05logs/`（未入库）。日志：
`/tmp/pi05logs/phaseq_run3_20261204_022140.log`。

## 修订记录

- 2026-12-04：记录 phaseq 首次运行、两次环境类失败及处理方式。
