"""Capture the integer normal branch of one Expert linear in the first action chunk."""

import hashlib
import json
from pathlib import Path

import numpy as np

from vla_tcs2.runtime_context import get_runtime_context
from .sparsity import pack_int4


def _codes(tensor, bits, label):
    values = tensor.detach().cpu().numpy()
    limit = 1 << (bits - 1)
    if (
        not values.size
        or not np.isfinite(values).all()
        or not np.array_equal(values, np.rint(values))
        or float(values.min()) < -limit
        or float(values.max()) >= limit
    ):
        raise ValueError(f"{label} must contain signed INT{bits} codes")
    return values.astype(np.int32 if bits == 32 else np.int8)


def _quantization(layer):
    specs = [layer.a_spec, layer.w_spec, layer.o_spec]
    if layer.method != "outlier" or any(
        (spec.kind, spec.bits, spec.enabled) != ("int", width, True)
        for spec, width in zip(specs, (8, 4, 8))
    ):
        raise ValueError("Expected an outlier A8W4O8 linear")
    intervals = {
        key: float(getattr(layer, key)) for key in ("a_interval", "w_interval", "o_interval")
    }
    if not all(np.isfinite(x) and x > 0 for x in intervals.values()):
        raise ValueError("Capture requires finite positive calibrated intervals")
    ratio = float(layer.outlier_ratio)
    if not 0 < ratio <= 1:
        raise ValueError("Capture requires a positive outlier ratio <= 1")
    return {"method": layer.method, "outlier_ratio": ratio, **intervals}


class ExpertLinearCapture:
    """Write one static W4 and the chronological denoise calls into a fresh directory."""

    def __init__(self, root, module_id, *, steps=10):
        if steps < 1:
            raise ValueError("steps must be positive")
        self.module_id = module_id
        self.steps = steps
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.generation_id = None
        self.quantization = None
        self.static = None
        self.calls = []

    def _save(self, filename, **arrays):
        path = self.root / filename
        np.savez_compressed(path, **arrays)
        return {"file": filename, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    def observe(
        self, layer, *, raw_input, a_code, w_code, a_protected, static_w_protected,
        normal_output, bias_code,
    ):
        import torch
        from vla_tcs2.quant.quant_spec import quant_awo

        if layer.module_id != self.module_id:
            raise ValueError(f"Capture target mismatch: {layer.module_id}")
        ctx = get_runtime_context()
        if ctx["phase"] != "denoise":
            return
        generation, step = ctx["generation_id"], ctx["flow_step"]
        if generation < 0:
            raise ValueError("Missing generation ID on target denoise call")
        if self.generation_id is None:
            self.generation_id = generation
        if generation != self.generation_id:
            if len(self.calls) != self.steps:
                raise ValueError("Generation changed before all expected steps were captured")
            return
        if step != len(self.calls) or step >= self.steps:
            raise ValueError(
                f"Expected denoise step {len(self.calls)} of {self.steps}, got {step}"
            )

        params = _quantization(layer)
        a8 = _codes(a_code, 8, "activation")
        w4 = _codes(w_code, 4, "weight")
        normal = _codes(normal_output, 32, "integer normal output")
        if w4.ndim != 2 or tuple(layer.weight.shape) != w4.shape:
            raise ValueError("Expected weight layout [N,K]")
        n, k = w4.shape
        if a8.ndim != 3 or a8.shape[0] != 1 or a8.shape[-1] != k:
            raise ValueError("Expected batch-one activation layout [1,M,K]")
        if tuple(raw_input.shape) != a8.shape or normal.shape != (*a8.shape[:-1], n):
            raise ValueError("Raw input or normal output shape disagrees with GEMM")

        if a_protected.dtype != torch.bool or tuple(a_protected.shape) not in ((k,), (1, 1, k)):
            raise ValueError("Expected one boolean outlier mask across K channels")
        channels = a_protected.detach().cpu().numpy().reshape(k)
        if static_w_protected.dtype != torch.bool or tuple(static_w_protected.shape) != (n, k):
            raise ValueError("Expected boolean static weight protection mask [N,K]")
        static_mask = static_w_protected.detach().cpu().numpy()
        bias = None if bias_code is None else _codes(bias_code, 32, "bias")
        if (layer.bias is None) != (bias is None) or (bias is not None and bias.shape != (n,)):
            raise ValueError("Bias codes disagree with target linear")

        if self.static is None:
            weight = layer.weight.detach().masked_fill(static_w_protected, 0).to(torch.float32)
            base_code = quant_awo(weight, layer.w_interval, layer.w_spec, out_dtype=torch.float32)
            self._weight = _codes(base_code, 4, "static weight")
            self._weight_mask = static_mask.copy()
            self._bias = bias
            self.quantization = params
            arrays = {"w4_packed": pack_int4(self._weight), "w_protected": static_mask}
            if bias is not None:
                arrays["bias_i32"] = bias
            self.static = {**self._save("static.npz", **arrays), "weight_shape": [n, k]}
        elif (
            params != self.quantization
            or not np.array_equal(static_mask, self._weight_mask)
            or not np.array_equal(bias, self._bias)
        ):
            raise ValueError("Static weight mask, bias or calibration changed during capture")

        # W_normal uses the union of static element outliers and this call's A channel outliers.
        expected_w4 = np.where(channels, 0, self._weight)
        if np.any(a8[..., channels]) or not np.array_equal(w4, expected_w4):
            raise ValueError("Saved operands or masks cannot reconstruct the observed normal GEMM")
        raw = raw_input.detach().cpu().contiguous()
        if not raw.is_floating_point() or not torch.isfinite(raw).all().item():
            raise ValueError("Expected finite floating-point input before quantization")
        # NumPy has no native bfloat16. Reinterpret its bits without a numeric conversion.
        if raw.dtype == torch.bfloat16:
            raw_storage = raw.view(torch.int16).numpy().view(np.uint16)
        else:
            raw_storage = raw.numpy()
        payload = self._save(
            f"step_{step:03d}.npz",
            raw_input=raw_storage, a8=a8, a_protected=channels, normal_i32=normal,
        )
        self.calls.append({
            **payload, "flow_step": step, "activation_shape": list(a8.shape),
            "raw_dtype": str(raw.dtype).removeprefix("torch."),
        })

    def finish(self):
        if len(self.calls) != self.steps:
            raise ValueError(f"Expected {self.steps} denoise calls, captured {len(self.calls)}")
        manifest = {
            "schema_version": 1,
            "module_id": self.module_id,
            "generation_id": self.generation_id,
            "steps_expected": self.steps,
            "quantization": self.quantization,
            "output_scope": "integer normal branch before dequantization and FP outlier terms",
            "static": self.static,
            "calls": self.calls,
        }
        temporary = self.root / "manifest.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.root / "manifest.json")
        return manifest
