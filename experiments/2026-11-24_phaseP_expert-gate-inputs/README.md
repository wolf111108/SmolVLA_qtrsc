# Phase P · Real Expert gate inputs

Capture the input to `expert.layers.0.mlp.gate_proj` during a closed-loop SmolVLA rollout. The capture covers the first action chunk of LIBERO Goal task 0, episode seed 1000, batch size 1. It records each of the ten denoising steps (0–9) separately and lets the episode finish.

The policy, calibration and quantization follow [Phase O](../2026-11-12_phaseO_rtl-bg-aw-sweep/docs/experiment_setup.md). The checkpoint is `lerobot/smolvla_libero@31d453f7edd78c839a8bbc39744a292686daf0de`. The Expert linear layers use A8W4O8 with a 1% outlier setting. The capture uses the active quantizer and the observation presented by the simulator.

## Run

From the repository root, activate the project's CUDA-enabled `smolvla_eval` environment with LeRobot, LIBERO and access to the pinned checkpoint. Fresh calibration also requires the calibration dataset.

```bash
exp=experiments/2026-11-24_phaseP_expert-gate-inputs
out=outputs/2026-11-24_phaseP_expert-gate-inputs
bash "$exp/scripts/run.sh" --preflight
bash "$exp/scripts/run.sh" --check-env
bash "$exp/scripts/run.sh" --output-dir "$out"
```

The first command checks the configuration, the second checks runtime dependencies and CUDA, and the third runs the rollout. Use a new output directory for every run. Add `--layer-index 7` to capture layer 7, for example (valid indices 0–15). The runner reuses a completed calibration from the default Phase L output after checking its model, source and 864 scale files. When that calibration is absent, it calibrates on eight `HuggingFaceVLA/libero@v3.0` demonstrations with stride 4 and seed 42. Use `--reuse-from PATH` for a specific Phase L output root or `--fresh-calibration` to calibrate explicitly.

## Trace and replay

| Output under `$out` | Contents |
|---|---|
| `trace/manifest.json` | Layer, generation ID, steps, shapes, dtypes, quantization intervals and file hashes |
| `trace/static.npz` | Packed signed W4 in row-major `[N,K]` order (even element in low nibble), static protected-weight mask and optional integer bias |
| `trace/step_000.npz` … `step_009.npz` | Original floating-point layer input, signed `a8[1,M,K]`, this step's protected K channels and observed `normal_i32[1,M,N]` |
| `verification.json`, `completed.json` | Integer replay summary and successful run marker |
| `execution.json`, `config.yaml`, `scale_audit.json`, `eval/eval_info.json` | Code and checkpoint provenance, resolved configuration, audited scales and episode outcome |

The input codes range from −128 to 127 for A8 and −8 to 7 for W4. Each step's A8 has zeros in the channels routed to the floating-point branch. The stored W4 already has zeros at statically protected weight elements. To recover the exact W4 used at a step, unpack it and zero its columns selected by that step's `a_protected`. BF16 raw inputs retain their original bit patterns in a `uint16` array.

Replay compares `A8 @ W4.T + bias_i32` (zero bias when absent) against the integer normal-branch output captured before dequantization. A single-digit RTL core can use A8 to derive a selected plane. The saved reference combines all digit contributions and includes the bias once. The full model also processes floating-point outliers and requantizes the combined output.

To repeat the check offline on a machine with NumPy, run from the repository root:

```bash
PYTHONPATH=src python -m vla_tcs2.hardware.paper.verify_expert_capture "$out/trace"
```

**Status.** A real rollout trace is pending. This experiment currently reports no measured operand distributions or hardware performance.
