"""Phase P capture contract. All inputs in this file are small, synthetic test fixtures."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla_tcs2.hardware.paper.expert_linear_capture import ExpertLinearCapture
from vla_tcs2.hardware.paper.verify_expert_capture import verify_trace
from vla_tcs2.hardware.quant_observer import observe_outlier_linear, outlier_linear_observer
from vla_tcs2.runtime_context import CURRENT_FLOW_STEP, CURRENT_GENERATION_ID, CURRENT_PHASE


MODULE = "expert.layers.0.mlp.gate_proj"


@contextmanager
def runtime(generation, step, phase="denoise"):
    labels = [(CURRENT_PHASE, phase), (CURRENT_GENERATION_ID, generation), (CURRENT_FLOW_STEP, step)]
    saved = [(var, var.set(value)) for var, value in labels]
    try:
        yield
    finally:
        for var, token in reversed(saved):
            var.reset(token)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ObserverBoundaryTests(unittest.TestCase):
    def test_selected_layer_worker_visibility_and_nested_cleanup(self):
        first, second = SimpleNamespace(), SimpleNamespace()
        sink, nested = list().append, list().append
        with ThreadPoolExecutor(max_workers=1) as worker:
            def from_worker(layer):
                return worker.submit(outlier_linear_observer, layer).result()

            with observe_outlier_linear(first, sink):
                self.assertIs(from_worker(first), sink)
                self.assertIsNone(from_worker(second))
                with observe_outlier_linear(second, nested):
                    self.assertIs(from_worker(first), sink)
                    self.assertIs(from_worker(second), nested)
                with self.assertRaises(RuntimeError), observe_outlier_linear(first, nested):
                    self.assertIs(from_worker(first), nested)
                    raise RuntimeError("interrupted evaluation")
                self.assertIs(from_worker(first), sink)
            self.assertIsNone(from_worker(first))
            self.assertIsNone(from_worker(second))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required for production forward")
class ProductionForwardTests(unittest.TestCase):
    def setUp(self):
        import torch
        from vla_tcs2.quant.quant_methods import quant_forward_with_outlier
        from vla_tcs2.quant_linear import QuantizedLinear

        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / "trace"
        self.writer = ExpertLinearCapture(self.root, MODULE, steps=2)
        self.forward = quant_forward_with_outlier
        self.layer = QuantizedLinear(5, 3, bias=True, a_bit=8, w_bit=4, o_bit=8, outlier_ratio=.01)
        self.layer.set_layer_info("expert_gate", 0, MODULE)
        self.layer.method = "outlier"
        self.layer.a_interval = self.layer.w_interval = self.layer.o_interval = 1.0
        with torch.no_grad():
            self.layer.weight.copy_(torch.tensor([[-8, 7, -1, 0, -3], [2, 1, 25, -4, 6], [1, 0, -6, 3, 5]]))
            self.layer.bias.copy_(torch.tensor([3, -2, 4]))
        self.raw = [
            torch.tensor([[[-1, -100, 0, 4, 5], [1.5, 5, -2, 3, 0]]], dtype=torch.bfloat16),
            torch.tensor([[[7, -1, -90, 3, -2], [1, -5, 3, 2, 0]]], dtype=torch.bfloat16),
        ]

    def call(self, generation, step, raw=None, callback=None, phase="denoise"):
        import torch

        with runtime(generation, step, phase), torch.no_grad():
            x = self.raw[0] if raw is None else raw
            with observe_outlier_linear(self.layer, callback or self.writer.observe):
                return self.forward(self.layer, x)

    def test_two_step_trace_matches_actual_quantized_forward(self):
        import torch

        self.call(12, -1, phase="prefill")
        with torch.no_grad():
            baseline = [self.forward(self.layer, x) for x in self.raw]
        for step, raw in enumerate(self.raw):
            self.assertTrue(torch.equal(self.call(17, step, raw), baseline[step]))
        self.call(18, 0)
        manifest = self.writer.finish()
        self.assertEqual(manifest, json.loads((self.root / "manifest.json").read_text()))
        self.assertEqual(manifest["generation_id"], 17)
        self.assertEqual([c["flow_step"] for c in manifest["calls"]], [0, 1])
        self.assertEqual(len(list(self.root.glob("*.npz"))), 3)
        self.assertEqual(verify_trace(self.root)["verified_elements"], 12)

        desc = manifest["static"]
        self.assertEqual(desc["sha256"], digest(self.root / desc["file"]))
        base = np.array([[-8, 7, -1, 0, -3], [2, 1, 0, -4, 6], [1, 0, -6, 3, 5]], dtype=np.int64)
        with np.load(self.root / desc["file"], allow_pickle=False) as static:
            # Signed low nibble first, across row boundaries, with one final padding nibble.
            np.testing.assert_array_equal(static["w4_packed"], [0x78, 0x0f, 0x2d, 0x01, 0x6c, 0x01, 0x3a, 0x05])
            self.assertEqual(np.argwhere(static["w_protected"]).tolist(), [[1, 2]])
            np.testing.assert_array_equal(static["bias_i32"], [3, -2, 4])

        for step, desc in enumerate(manifest["calls"]):
            self.assertEqual(desc["sha256"], digest(self.root / desc["file"]))
            self.assertEqual(desc["raw_dtype"], "bfloat16")
            with np.load(self.root / desc["file"], allow_pickle=False) as payload:
                self.assertNotIn("w4_packed", payload)
                expected_bits = self.raw[step].view(torch.int16).numpy().view(np.uint16)
                np.testing.assert_array_equal(payload["raw_input"], expected_bits)
                channel = step + 1
                self.assertEqual(np.flatnonzero(payload["a_protected"]).tolist(), [channel])
                expected_a = np.rint(self.raw[step].float().numpy()).astype(np.int64)
                expected_a[..., channel] = 0
                np.testing.assert_array_equal(payload["a8"], expected_a)
                expected_w = base.copy()
                expected_w[:, channel] = 0
                np.testing.assert_array_equal(payload["normal_i32"], expected_a @ expected_w.T + [3, -2, 4])

    def test_incomplete_duplicate_and_mixed_generation_are_rejected(self):
        with self.assertRaises(ValueError):
            self.call(21, 1)
        self.call(21, 0)
        with self.assertRaises(ValueError):
            self.call(21, 0)
        with self.assertRaises(ValueError):
            self.call(22, 1)
        with self.assertRaises(ValueError):
            self.writer.finish()
        self.assertFalse((self.root / "manifest.json").exists())

    def test_runtime_weight_mask_must_match_observed_codes(self):
        def corrupt(layer, **observed):
            observed["w_code"] = observed["w_code"].clone()
            # A's protected channel on this call: incorrect W has no effect on A @ W.T.
            observed["w_code"][0, 1] = 7
            self.writer.observe(layer, **observed)

        with self.assertRaises(ValueError):
            self.call(8, 0, callback=corrupt)
        self.assertFalse((self.root / "manifest.json").exists())


class OfflineVerificationTests(unittest.TestCase):
    """Generate an independent file-format fixture with hand-computed A8×W4+b."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        static = self.save(
            "static.npz",
            w4_packed=np.array([0x78, 0x0f, 0x0d], np.uint8),  # W = [-8, 7, -1, 0, -3].
            w_protected=np.array([[False, False, False, True, False]]),
            bias_i32=np.array([3], np.int32),
        )
        fixtures = [
            ([[-1, -100, 0, 4, 5], [1.5, 5, -2, 3, 0]], 1, [-4, -11]),
            ([[7, -1, -90, 3, -2], [1, -5, 3, 2, 0]], 2, [-54, -40]),
        ]
        calls = []
        for step, (values, channel, answers) in enumerate(fixtures):
            raw = np.array([values], np.float32)
            mask = np.arange(5) == channel
            a8 = np.rint(raw).astype(np.int8)
            a8[..., mask] = 0
            desc = self.save(
                f"step_{step:03d}.npz", raw_input=raw, a8=a8, a_protected=mask,
                normal_i32=np.array(answers, np.int32).reshape(1, 2, 1),
            )
            calls.append(dict(desc, flow_step=step, activation_shape=[1, 2, 5], raw_dtype="float32"))
        self.manifest = {
            "schema_version": 1, "module_id": MODULE, "generation_id": 17, "steps_expected": 2,
            "quantization": dict(method="outlier", outlier_ratio=.01, a_interval=1., w_interval=1., o_interval=1.),
            "output_scope": "integer normal branch before dequantization and FP outlier contributions",
            "static": dict(static, weight_shape=[1, 5]), "calls": calls,
        }
        self.write_manifest()

    def save(self, name, **arrays):
        path = self.root / name
        np.savez_compressed(path, **arrays)
        return dict(file=name, sha256=digest(path))

    def write_manifest(self):
        (self.root / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_signed_odd_k_bias_and_two_dynamic_masks(self):
        result = verify_trace(self.root)
        self.assertEqual(result["verified_steps"], 2)
        self.assertEqual(result["verified_elements"], 4)

    def test_hash_mismatch(self):
        self.manifest["static"]["sha256"] = "0" * 64
        self.write_manifest()
        with self.assertRaises(ValueError):
            verify_trace(self.root)

    def test_reference_changed_even_with_updated_hash(self):
        desc = self.manifest["calls"][1]
        with np.load(self.root / desc["file"], allow_pickle=False) as archive:
            arrays = dict(archive)
        arrays["normal_i32"][0, 1, 0] += 1
        desc.update(self.save(desc["file"], **arrays))
        self.write_manifest()
        with self.assertRaises(ValueError):
            verify_trace(self.root)

    def test_raw_activation_changed_even_with_updated_hash(self):
        desc = self.manifest["calls"][0]
        with np.load(self.root / desc["file"], allow_pickle=False) as archive:
            arrays = dict(archive)
        # An unprotected value changes its rounded code, leaving A8/W4/result intact.
        arrays["raw_input"][0, 0, 4] = 6.0
        desc.update(self.save(desc["file"], **arrays))
        self.write_manifest()
        with self.assertRaises(ValueError):
            verify_trace(self.root)

    def test_missing_or_repeated_step(self):
        self.manifest["calls"][1]["flow_step"] = 0
        self.write_manifest()
        with self.assertRaises(ValueError):
            verify_trace(self.root)
        self.manifest["calls"].pop()
        self.write_manifest()
        with self.assertRaises(ValueError):
            verify_trace(self.root)


if __name__ == "__main__":
    unittest.main()
