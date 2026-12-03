"""Shared Goal INT8 protocol validation; no Torch import at module load."""
import hashlib
import json
import math
from pathlib import Path
import pickle


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_ids(vlm_layers=16, expert_layers=16):
    linear, mm = {}, {}
    for comp, depth in (('vlm', vlm_layers), ('expert', expert_layers)):
        for i in range(depth):
            for group, ops in (('self_attn', ('q_proj', 'k_proj', 'v_proj', 'o_proj')),
                               ('mlp', ('gate_proj', 'up_proj', 'down_proj'))):
                for op in ops:
                    linear[f'{comp}.layers.{i}.{group}.{op}'] = comp
            for op in ('qk', 'pv'):
                mm[f'{comp}.layer.{i}.{op}'] = comp
    return linear, mm


def audit_scales(modules, scale_dir):
    modules = list(modules)
    require(bool(modules), 'No quantized modules to audit')
    entries = []
    for m in sorted(modules, key=lambda x: x.module_id):
        for i, filename in enumerate(m._scale_file_paths()):
            path = Path(filename)
            with path.open('rb') as f:
                value = pickle.load(f)
            entry = {'file': path.name, 'module_id': m.module_id, 'sha256': digest(path)}
            if i == 0 and getattr(m, 'method', '') in ('outlier_channel', 'pot_ao_outlier_channel'):
                import torch
                require(isinstance(value, torch.Tensor) and value.shape == (m.out_features,),
                        f'Expected {m.out_features} output channel scales: {path}')
                require((value.isfinite() & (value > 0)).all().item(), f'Invalid scale: {path}')
                entry.update(channels=m.out_features, minimum=value.min().item(), maximum=value.max().item())
            else:
                value = float(value)
                require(math.isfinite(value) and value > 0, f'Invalid scale: {path}')
                entry['value'] = value
            entries.append(entry)
    names = {e['file'] for e in entries}
    require(len(entries) == len(names) == 3 * len(modules), 'Expected three independent scales per site')
    require({p.name for p in scale_dir.glob('*.p')} == names, 'Missing/extra scale files')
    return entries
