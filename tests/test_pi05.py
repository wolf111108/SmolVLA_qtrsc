"""Exercise the pinned LeRobot π₀.₅ policy on CPU with reduced model dimensions."""

import csv
import json
from pathlib import Path

import pytest
import torch

from vla_tcs2.model_wrapper import ModelWrapper
from vla_tcs2.quant_linear import QuantizedLinear
from vla_tcs2.quant_matmul import QuantizedMatMul
from vla_tcs2.runtime_context import get_runtime_context
from vla_tcs2.stats.goal_protocol import audit_scales, expected_ids


def tiny_pi05(monkeypatch, depth=2):
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.pi05 import PI05Config, PI05Policy, modeling_pi05 as pi
    from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

    def gemma_size(variant):
        width = 32 if variant == "gemma_2b" else 16
        return pi.GemmaConfig(width, depth, width * 2, 2, 1, 8)

    original_paligemma = pi.PaliGemmaForConditionalGenerationWithPiGemma
    original_expert = pi.PiGemmaForCausalLM

    def small_paligemma(config):
        config.text_config.vocab_size = 64
        vision = config.vision_config
        vision.hidden_size, vision.intermediate_size = 16, 32
        vision.num_attention_heads, vision.num_hidden_layers = 2, 1
        vision.projection_dim = config.text_config.hidden_size
        return original_paligemma(config=config)

    def small_expert(config):
        config.vocab_size = 64
        return original_expert(config=config)

    monkeypatch.setattr(pi, "get_gemma_config", gemma_size)
    monkeypatch.setattr(pi, "PaliGemmaForConditionalGenerationWithPiGemma", small_paligemma)
    monkeypatch.setattr(pi, "PiGemmaForCausalLM", small_expert)
    return PI05Policy(PI05Config(
        device="cpu", dtype="bfloat16", image_resolution=(28, 28),
        chunk_size=3, n_action_steps=2, num_inference_steps=2,
        input_features={OBS_IMAGES + ".image": PolicyFeature(FeatureType.VISUAL, (3, 28, 28)),
                        OBS_STATE: PolicyFeature(FeatureType.STATE, (8,))},
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (7,))},
    )).eval()


def test_pi05_policy_calibration_cache_and_quantization(monkeypatch, tmp_path):
    from lerobot.utils.constants import OBS_IMAGES, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
    from vla_tcs2 import calibration
    from vla_tcs2.stats.bit_group import observe_modules
    from vla_tcs2.stats.rtl_bit_group import RTLBitGroupCollector

    torch.manual_seed(17)
    policy = tiny_pi05(monkeypatch)
    cfg = {"model": {"type": "pi05", "device": "cpu"},
           "quantization": {"enabled": True, "scale_dir": str(tmp_path),
                            "quantize_matmul": True, "method": "outlier", "outlier_ratio": 0.01,
                            "qk_matmul": {"O_bit": 8}, "pv_matmul": {"O_bit": 8},
                            "linear": {"overrides": [{"target": {"component": "expert"},
                                                      "config": {"w_bit": 4}}]}}}
    batch = {OBS_IMAGES + ".image": torch.rand(1, 3, 28, 28),
             OBS_LANGUAGE_TOKENS: torch.tensor([[1, 2, 0]]),
             OBS_LANGUAGE_ATTENTION_MASK: torch.tensor([[True, True, False]])}

    def predict():
        torch.manual_seed(42)
        return policy.predict_action_chunk(batch)

    native = predict()
    wrapper = ModelWrapper(cfg)
    monkeypatch.setattr(wrapper, "_load_model", lambda: policy)
    wrapper.build(mode="raw").eval()
    torch.testing.assert_close(predict(), native, rtol=0, atol=0)
    modules = [m for m in policy.modules() if isinstance(m, (QuantizedLinear, QuantizedMatMul))]
    linear, mm = expected_ids(2, 2)
    assert {m.module_id for m in modules} == (linear | mm).keys()
    for m in modules:
        if isinstance(m, QuantizedLinear):
            assert m.w_bit == (4 if linear[m.module_id] == "expert" else 8)
    wrapper.set_mode("scale_inspection")
    monkeypatch.setattr(calibration, "prepare_calibration_batches", lambda **kw: [batch])
    calibration.calibrate(policy, cfg)
    assert len(audit_scales(modules, tmp_path)) == 3 * len(modules)
    wrapper.set_mode("quant_forward")
    wrapper.stat_manager.enable_sparsity(enable=True)
    collector = RTLBitGroupCollector(pa_values=(8,), num_steps=2)
    with observe_modules(modules, collector):
        output = predict()
    assert output.shape == (1, 3, 7) and torch.isfinite(output).all()
    assert {key[1] for key in collector.observed_calls} == (linear | mm).keys()
    for (comp, mid, phase, step, kind, role), shapes in collector.shapes.items():
        if mid.endswith(".qk") and role == "B":
            assert shapes == {(1, 2, 8, 7 if comp == "vlm" else 10)}
            assert kind == ("self" if comp == "vlm" else "prefix_and_suffix")
        assert (phase, step) in ([("prefill", -1)] if comp == "vlm" else [("denoise", 0), ("denoise", 1)])
    assert {k[3] for k in collector.shapes if k[0] == "expert"} == {0, 1}
    assert get_runtime_context()["phase"] == "unknown"
    manager = wrapper.stat_manager
    assert manager.collect_model_weight_sparsity(policy) == len(linear)
    assert manager.export_workload_csv(policy, str(tmp_path / "workload.csv")) > 0
    with (tmp_path / "workload.csv").open() as f:
        up = [row for row in csv.DictReader(f) if row["module_id"] == "vlm.layers.0.mlp.up_proj"]
    assert {r["tensor_role"] for r in up} == {"activation", "output"}
    assert all(float(r["MACs"]) == 7 * 32 * 64 for r in up)
    assert {key[0] for key in manager.per_role_sparsity} == (linear | mm).keys()


def test_pi05_load_requires_complete_checkpoint(monkeypatch, tmp_path):
    from safetensors.torch import save_file
    from vla_tcs2.pi05 import load_pi05

    model = tiny_pi05(monkeypatch)
    model.config.save_pretrained(tmp_path)
    state = model.state_dict()
    # Match the public safetensors checkpoint: one copy of the tied weights.
    embed = "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
    head = "model.paligemma_with_expert.paligemma.lm_head.weight"
    state[head] = state.pop(embed)
    weights = tmp_path / "model.safetensors"
    save_file(state, weights)
    settings = {"path": str(tmp_path), "device": "cpu"}
    loaded = load_pi05(settings)
    torch.testing.assert_close(loaded.state_dict()[embed], state[head], atol=0, rtol=0)
    del state["model.action_in_proj.weight"]
    save_file(state, weights)
    with pytest.raises(RuntimeError, match="model.action_in_proj.weight"):
        load_pi05(settings)

def test_pi05_phaseq_selects_and_verifies_both_blocks(monkeypatch, tmp_path):
    """Two action chunks with the production quantizers and a small 18-layer policy."""
    import huggingface_hub
    import numpy as np
    from lerobot.utils.constants import OBS_IMAGES, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
    from vla_tcs2 import calibration, eval as evaluation
    from vla_tcs2.stats import bg_experiment
    from vla_tcs2.stats.block_profile import verify_sample

    monkeypatch.chdir(Path.cwd())  # The experiment entry point runs from the repo root.
    monkeypatch.setenv("VLA_TENSOR_DUMP_DIR", "")
    policy = tiny_pi05(monkeypatch, depth=18)
    policy.config.num_inference_steps = 10
    policy.config.chunk_size = policy.config.n_action_steps = 10
    batch = {OBS_IMAGES + ".image": torch.rand(1, 3, 28, 28),
             OBS_LANGUAGE_TOKENS: torch.tensor([[1, 2, 0]]),
             OBS_LANGUAGE_ATTENTION_MASK: torch.tensor([[True, True, False]])}
    monkeypatch.setattr(bg_experiment, "check_environment", lambda: {})
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo_id, revision: tmp_path / revision)
    monkeypatch.setattr(ModelWrapper, "_load_model", lambda self: policy)
    monkeypatch.setattr(calibration, "prepare_calibration_batches", lambda **kwargs: [batch])

    def evaluate(policy, cfg, dest):
        assert cfg["evaluation"]["env"]["task_ids"] == [0]
        assert cfg["evaluation"]["n_episodes"] == 1 and cfg["evaluation"]["seed"] == 1000
        assert cfg["calibration"]["episodes"] == 8 and cfg["calibration"]["frame_stride"] == 4
        assert cfg["evaluation"]["rename_map"] == {}
        for _ in range(2):
            assert torch.isfinite(policy.predict_action_chunk(batch)).all()
        return {"overall": {"n_episodes": 1}}

    monkeypatch.setattr(evaluation, "evaluate", evaluate)
    out = tmp_path / "phaseq"
    exp = Path(__file__).resolve().parents[1] / "experiments/2026-12-03_pi05-goal"
    bg_experiment.main(exp, "pi05-block-profile", ["--fresh-calibration", "--output-dir", str(out)])
    assert json.loads((out / "completed.json").read_text())["status"] == "PASS"
    coverage = json.loads((out / "coverage.json").read_text())
    assert coverage["sites"] == 324 and coverage["runtime_role_keys"] == 18 * 11 * 11
    assert coverage["calls"] == 2 * coverage["runtime_role_keys"]
    assert any(row["module_id"] == "expert.layers.17.mlp.up_proj" and row["flow_step"] == 9
               for row in coverage["shapes"])
    assert len(list(out.rglob("*.npz"))) == 18 and not (out / "first_chunk").exists()
    selection = json.loads((out / "selection.json").read_text())["components"]
    for component, choice in selection.items():
        assert len(choice["ranking"]) == 18 and choice["compared_planes"] == 36
        directory = out / choice["directory"]
        manifest = json.loads((directory / "manifest.json").read_text())
        assert len(manifest["operators"]) == 9
        for record in manifest["operators"]:
            assert record["flow_step"] == (-1 if component == "vlm" else 0)
            with np.load(directory / record["file"], allow_pickle=False) as z:
                expected_bits = 4 if component == "expert" and record["rhs_kind"] == "linear_weight" else 8
                assert int(z["rhs_bits"]) == expected_bits
                np.testing.assert_array_equal(z["a_mk"].astype(np.int64) @ z["b_kn"] + z["bias_i32"],
                                              z["normal_i32"])
            assert verify_sample(directory / record["file"]) == record["sample_lhs_skip"]
