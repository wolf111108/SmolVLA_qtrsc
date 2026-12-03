"""Experiment constants and lightweight validation (no Torch dependency)."""
from copy import deepcopy
import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from vla_tcs2.stats.goal_protocol import digest, expected_ids as decoder_site_ids, require, write
EXP = Path(__file__).resolve().parents[1]
POLICY = os.environ.get('VLA_GOAL_POLICY', 'smolvla')
require(POLICY in ('smolvla', 'pi05'), f'Unknown Goal policy: {POLICY}')
PI05_EXP = ROOT / 'experiments/2026-12-03_pi05-goal'
MATRIX = POLICY == 'pi05' and os.environ.get('PI05_KV_MATRIX') == '1'
QUICK = POLICY == 'pi05' and os.environ.get('PI05_QUICK') == '1'
OUT = ROOT / 'outputs' / EXP.name
if POLICY == 'pi05':
    run_root = Path(os.environ.get('PI05_RUN_DIR') or ROOT / 'outputs' / PI05_EXP.name)
    if MATRIX:
        run_root = run_root / 'kv_matrix'
    OUT = run_root.resolve() / ('quick' if QUICK else 'full')


def expected_ids(depths=None):
    if depths is None:
        # Independent reference for the two pinned benchmark checkpoints.
        depth = 18 if POLICY == 'pi05' else 16
        depths = {'vlm': depth, 'expert': depth}
    return decoder_site_ids(depths['vlm'], depths['expert'])


PHASE_L_ARMS = ('baseline', 'a8w8', 'a8w4_expert')
# arm -> (VLM prefix cache bits, expert activation bits, expert weight bits)
KV_MATRIX = {
    'kv8_a8w8': (8, 8, 8),
    'kv8_a8w4': (8, 8, 4),
    'kv4_a8w4': (4, 8, 4),
    'kv4_a4w4': (4, 4, 4),
}
ARMS = ('baseline', *KV_MATRIX) if MATRIX else PHASE_L_ARMS
QUANT_ARMS = ARMS[1:]


def source_fingerprint():
    files = [ROOT / 'pyproject.toml']
    for directory, pattern in ((ROOT / 'src', '*.py'),
                               (ROOT / 'lerobot_current/src', '*.py'),
                               (EXP / 'scripts', '*.py'), (EXP / 'configs', '*.yaml')):
        files.extend(directory.rglob(pattern))
    if POLICY == 'pi05':
        files.extend([PI05_EXP / 'pi05.yaml', PI05_EXP / 'run.sh'])
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}


def weight_bits(arm, comp):
    if arm in KV_MATRIX and comp == 'expert':
        return KV_MATRIX[arm][2]
    return 4 if arm == 'a8w4_expert' and comp == 'expert' else 8


def activation_bits(arm, comp):
    return KV_MATRIX[arm][1] if arm in KV_MATRIX and comp == 'expert' else 8


def matrix_configs(templates):
    configs = {'baseline': templates['baseline']}
    for arm, (kv_bits, a_bits, _) in KV_MATRIX.items():
        cfg = deepcopy(templates['a8w8'])
        cfg['output_dir'] = str(OUT / 'eval' / arm)
        q = cfg['quantization']
        q.update(scale_dir=str(OUT / 'scales' / arm), prefix_kv_bits=kv_bits,
                 weight_quant_granularity='per_output_channel', outlier_ratio=0.001)
        for rule in q['linear']['overrides']:
            comp = rule['target']['component']
            rule['config'].update(a_bit=activation_bits(arm, comp), w_bit=weight_bits(arm, comp),
                                  outlier_ratio=0.001)
        for op in ('qk_matmul', 'pv_matmul'):
            q[op]['outlier_ratio'] = 0.001
        q['matmul_by_component'] = {'expert': {
            op: {'A_bit': a_bits, 'B_bit': a_bits} for op in ('qk_matmul', 'pv_matmul')
        }}
        configs[arm] = cfg
    return configs


def load_configs():
    configs = {arm: yaml.safe_load((EXP / f'configs/{arm}.yaml').read_text()) for arm in PHASE_L_ARMS}
    if POLICY == 'pi05':
        pi05 = yaml.safe_load((PI05_EXP / 'pi05.yaml').read_text())
        for arm, cfg in configs.items():
            cfg['model'] = dict(pi05['model'])
            cfg['output_dir'] = str(OUT / 'eval' / arm)
            cfg['quantization']['scale_dir'] = str(OUT / 'scales' / arm)
            cfg['evaluation']['rename_map'] = {}
            if QUICK:
                cfg['calibration'].update(episodes=1, frame_stride=32)
    # All differences must be intentional: mode/stat collection, W4, output/scale paths.
    reference = None
    for arm, cfg in configs.items():
        normalized = json.loads(json.dumps(cfg))
        normalized.pop('output_dir')
        q = normalized['quantization']
        q.pop('scale_dir')
        require(q['mode'] == ('raw' if arm == 'baseline' else 'quant_forward'), 'Wrong mode')
        q['mode'] = 'raw'
        normalized['sparsity']['enabled'] = False
        for rule in q['linear']['overrides']:
            comp = rule['target']['component']
            require(rule['config']['w_bit'] == weight_bits(arm, comp), 'Wrong weight precision')
            rule['config']['w_bit'] = 8
        if reference is None:
            reference = normalized
        require(normalized == reference, f'Uncontrolled arm difference: {arm}')
        require(q['enabled'] and q['quantize_matmul'] and q['method'] == 'outlier', 'INT QK/PV required')
        for op in ('qk_matmul', 'pv_matmul'):
            require(tuple(q[op][k] for k in ('A_bit', 'B_bit', 'O_bit')) == (8, 8, 8), 'QK/PV must be INT8')
        require(cfg['evaluation']['env']['task_ids'] == list(range(10)), 'All Goal tasks required')
        require(cfg['evaluation']['n_episodes'] == 10, '10 episodes per task required')
    require(len({c['quantization']['scale_dir'] for c in configs.values()}) == 3, 'Separate scale directories required')
    return matrix_configs(configs) if MATRIX else configs
