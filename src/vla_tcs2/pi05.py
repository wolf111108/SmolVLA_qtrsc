"""LeRobot π₀.₅ inference PTQ for PaliGemma text and the Gemma action expert."""

from copy import copy
from pathlib import Path

import torch
from torch.nn import functional as F

from vla_tcs2.model_wrapper import (
    create_quantized_matmul,
    resolve_matmul_scale_group,
    wrap_decoder_linears,
)
from vla_tcs2.runtime_context import CURRENT_ATTN_KIND


def load_pi05(settings):
    from huggingface_hub import snapshot_download
    from lerobot.policies.pi05 import PI05Config, PI05Policy
    from safetensors.torch import load_file

    source = settings.get("path")
    if not source:
        raise ValueError("π₀.₅ requires model.path")
    path = Path(source).expanduser()
    if not path.is_dir():
        path = Path(snapshot_download(
            repo_id=source, revision=settings.get("revision"),
            allow_patterns=["config.json", "model.safetensors", "policy_*"],
        ))
    # Resolve once so processor state, config and weights use the same revision.
    cfg = PI05Config.from_pretrained(str(path))
    if not isinstance(cfg, PI05Config):
        raise ValueError(f"Expected a pi05 checkpoint at {path}")
    cfg.pretrained_path = path
    for key, value in settings.get("overrides", {}).items():
        if not hasattr(cfg, key):
            raise ValueError(f"Unknown PI05 config override: {key}")
        setattr(cfg, key, value)
    if "device" in settings:
        cfg.device = settings["device"]
    if not 0 < cfg.n_action_steps <= cfg.chunk_size or cfg.num_inference_steps < 1:
        raise ValueError("Invalid PI05 action horizon or denoising step count")

    # The pinned upstream PI05 loader catches weight-loading exceptions and
    # returns the fresh model. Experiments must fail if any weight is missing.
    state = load_file(str(path / "model.safetensors"))
    model = PI05Policy(cfg)
    state = model._fix_pytorch_state_dict_keys(state, cfg)
    state = {(k if k.startswith("model.") else f"model.{k}"): v for k, v in state.items()}
    model.load_state_dict(model._prepare_pretrained_state_dict(state), strict=True)
    return model.eval()


def pi05_eager_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Gemma eager attention after native RoPE/cache update, before the output projection."""
    from transformers.models.gemma.modeling_gemma import repeat_kv

    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    # Suffix queries attend jointly to cached prefix and current suffix K/V.
    kind = "self" if module.quant_qk.module_id.startswith("vlm.") else "prefix_and_suffix"
    token = CURRENT_ATTN_KIND.set(kind)
    try:
        scores = module.quant_qk(query, key.transpose(-2, -1)) * scaling
        if attention_mask is not None:
            scores = scores + attention_mask
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        probs = F.dropout(probs, p=dropout, training=module.training)
        output = module.quant_pv(probs, value).transpose(1, 2).contiguous()
        return output, probs
    finally:
        CURRENT_ATTN_KIND.reset(token)


def _fake_quant_cache_tensor(tensor, bits, ratio):
    """Q/DQ [batch, KV head, prefix token, feature], one scale per head/feature."""
    from vla_tcs2.quant.scale_methods import get_outlier_mask_1d

    # Each environment has its own range and FP side path.
    mask = torch.stack([get_outlier_mask_1d(sample, ratio) for sample in tensor])
    normal = tensor.float().masked_fill(mask, 0)
    limit = 1 << (bits - 1)
    scale = normal.abs().amax(dim=-2, keepdim=True).clamp_min(1e-10) / (limit - 0.5)
    codes = (normal / scale).round().clamp(-limit, limit - 1)
    return torch.where(mask, tensor, (codes * scale).to(tensor.dtype))


def _wrap_prefix_cache(decoder, bits, ratio):
    """LeRobot calls decoder.forward directly, then clones this cache for each expert step."""
    if bits not in (4, 8):
        raise ValueError(f"Unsupported π₀.₅ prefix KV precision: {bits}")
    original = decoder.forward
    decoder.quantized_prefix_writes = 0

    def forward(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get("use_cache") and decoder.layers[0].self_attn.q_proj.mode != "raw":
            layers = result.past_key_values.layers
            if len(layers) != len(decoder.layers):
                raise ValueError("Incomplete π₀.₅ prefix KV cache")
            for layer in layers:
                layer.keys = _fake_quant_cache_tensor(layer.keys, bits, ratio)
                layer.values = _fake_quant_cache_tensor(layer.values, bits, ratio)
            decoder.quantized_prefix_writes += 1
        return result

    decoder.forward = forward


def wrap_pi05(policy, quant_config, mode, stat_manager):
    from transformers.models.gemma import modeling_gemma

    if any((quant_config.get(name) or {}).get("enabled") for name in ("vision", "connector")):
        raise ValueError("π₀.₅ quantization covers the text decoder and action expert")
    if policy.config.compile_model:
        raise ValueError("Use compile_model=false for instrumented π₀.₅ inference")
    backbone = policy.model.paligemma_with_expert
    groups = (
        ("vlm", backbone.paligemma.model.language_model.layers),
        ("expert", backbone.gemma_expert.model.layers),
    )
    wrap_decoder_linears(groups, quant_config, mode, stat_manager)
    if "prefix_kv_bits" in quant_config:
        _wrap_prefix_cache(backbone.paligemma.model.language_model,
                           quant_config["prefix_kv_bits"], quant_config["outlier_ratio"])
    if not quant_config.get("quantize_matmul", False):
        return

    backend = "vla_tcs2_pi05_eager"
    modeling_gemma.ALL_ATTENTION_FUNCTIONS[backend] = pi05_eager_attention
    granularity = quant_config.get("matmul_scale_granularity", "per_site")
    for component, layers in groups:
        component_config = dict(quant_config)
        for name, settings in quant_config.get("matmul_by_component", {}).get(component, {}).items():
            component_config[name] = {**quant_config[name], **settings}
        for index, layer in enumerate(layers):
            attn = layer.self_attn
            if not isinstance(attn, modeling_gemma.GemmaAttention):
                raise TypeError(f"Unsupported {component} attention class: {type(attn).__name__}")
            for op in ("qk", "pv"):
                name = f"{op}_matmul"
                module = create_quantized_matmul(name, index, component_config, mode)
                module.set_layer_info(name, index, f"{component}.layer.{index}.{op}")
                group = resolve_matmul_scale_group(component, index, op, granularity)
                module.set_scale_group(*group)
                module._stat_manager = stat_manager
                if stat_manager is not None:
                    stat_manager.register_layer(*group)
                setattr(attn, f"quant_{op}", module)
            # sample_actions/denoise_step set the decoder's shared config to
            # eager every call. Only these attention instances use our backend.
            attn.config = copy(attn.config)
            attn.config._attn_implementation = backend
