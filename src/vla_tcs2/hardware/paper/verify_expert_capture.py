"""Independently replay the captured A8 x W4 normal GEMMs with NumPy."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .sparsity import unpack_int4


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _archive(root, record, filename):
    _require(record["file"] == filename, f"Expected archive {filename}")
    path = root / filename
    _require(hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"],
             f"SHA-256 mismatch for {filename}")
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def _array(arrays, name, dtype, shape):
    value = arrays[name]
    _require(value.dtype == dtype and value.shape == shape,
             f"{name}: expected {np.dtype(dtype)} {shape}, got {value.dtype} {value.shape}")
    return value


def _check_input(raw, raw_dtype, codes, channels, interval, step):
    if raw_dtype == "bfloat16":
        raw = (raw.astype(np.uint32) << np.uint32(16)).view(np.float32)
    values = raw.astype(np.float32, copy=True)
    _require(np.isfinite(values).all(), f"Non-finite raw input at step {step}")
    values[..., channels] = 0
    scale = np.float32(interval)
    # PyTorch backends may implement scalar division as x * (1 / scale).
    # At FP32 rounding boundaries the two operations can select adjacent codes.
    for scaled in (values / scale, values * (np.float32(1) / scale)):
        expected = np.rint(scaled).clip(-128, 127).astype(np.int8)
        if np.array_equal(expected, codes):
            return
    raise ValueError(f"Raw input, scale and protected channels disagree with A8 at step {step}")


def _verify(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    _require(manifest["schema_version"] == 1, "Unsupported capture schema")
    steps, calls = manifest["steps_expected"], manifest["calls"]
    _require(type(steps) is int and steps > 0 and len(calls) == steps, "Incomplete capture")
    _require(type(manifest["generation_id"]) is int and manifest["generation_id"] >= 0,
             "Missing generation ID")
    quant = manifest["quantization"]
    _require(quant["method"] == "outlier" and 0 < quant["outlier_ratio"] <= 1,
             "Invalid outlier configuration")
    for key in ("a_interval", "w_interval", "o_interval"):
        _require(np.isfinite(quant[key]) and quant[key] > 0, f"Invalid {key}")

    descriptor = manifest["static"]
    n, k = descriptor["weight_shape"]
    _require(all(type(d) is int and d > 0 for d in (n, k)), "Invalid weight shape")
    static = _archive(root, descriptor, "static.npz")
    packed = _array(static, "w4_packed", np.uint8, ((n * k + 1) // 2,))
    weights = unpack_int4(packed, (n, k))
    static_mask = _array(static, "w_protected", np.bool_, (n, k))
    _require(not weights[static_mask].any(), "Static protected weight codes must be zero")
    bias = _array(static, "bias_i32", np.int32, (n,)) if "bias_i32" in static else None

    checked = 0
    raw_types = {"bfloat16": np.uint16, "float16": np.float16,
                 "float32": np.float32, "float64": np.float64}
    for step, call in enumerate(calls):
        _require(call["flow_step"] == step, f"Expected flow step {step}")
        arrays = _archive(root, call, f"step_{step:03d}.npz")
        batch, m, width = call["activation_shape"]
        _require(batch == 1 and type(m) is int and m > 0 and width == k,
                 f"Invalid activation shape at step {step}")
        shape = (1, m, k)
        _require(call["raw_dtype"] in raw_types, f"Invalid raw dtype at step {step}")
        raw = _array(arrays, "raw_input", raw_types[call["raw_dtype"]], shape)
        a8 = _array(arrays, "a8", np.int8, shape)
        channels = _array(arrays, "a_protected", np.bool_, (k,))
        _check_input(raw, call["raw_dtype"], a8, channels, quant["a_interval"], step)
        normal = _array(arrays, "normal_i32", np.int32, (1, m, n))
        effective_w = weights.astype(np.int64)
        effective_w[:, channels] = 0
        replay = a8.astype(np.int64) @ effective_w.T
        if bias is not None:
            replay += bias
        if not np.array_equal(replay, normal):
            idx = tuple(np.argwhere(replay != normal)[0])
            raise ValueError(f"Step {step}, output {idx}: replay {replay[idx]}, captured {normal[idx]}")
        checked += normal.size

    return {"status": "PASS", "module_id": manifest["module_id"],
            "generation_id": manifest["generation_id"], "verified_steps": steps,
            "verified_elements": checked}


def verify_trace(trace_dir):
    """Verify archive integrity and every output, including optional integer bias."""
    try:
        return _verify(Path(trace_dir))
    except (OSError, KeyError, TypeError, BadZipFile) as exc:
        raise ValueError(f"Invalid trace at {trace_dir}: {exc}") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    print(json.dumps(verify_trace(parser.parse_args().trace_dir), indent=2))
