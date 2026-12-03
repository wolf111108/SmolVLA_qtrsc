"""Pinned, isolated calibration and Goal evaluation for three matched arms."""
import argparse
import json
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys

import yaml

from common import (ARMS, QUANT_ARMS, ROOT, OUT, POLICY, MATRIX, digest, expected_ids, load_configs,
                    require, source_fingerprint, activation_bits, weight_bits, write)

sys.path.insert(0, str(ROOT / 'src'))
from vla_tcs2.stats.goal_protocol import audit_scales


def prepare(resume=False):
    from huggingface_hub import snapshot_download
    if resume and (OUT / 'prepared.json').exists():
        check_prepared()
        return
    require(not (OUT / 'prepared.json').exists(), 'Already prepared; archive outputs/scales for a new run')
    configs = load_configs()
    mc = configs['baseline']['model']
    checkpoint_repo = mc['path']
    snapshot = Path(snapshot_download(repo_id=mc['path'], revision=mc['revision'])).resolve()
    require(snapshot.name == mc['revision'], 'Checkpoint revision mismatch')
    OUT.mkdir(parents=True, exist_ok=True)
    for arm, cfg in configs.items():
        cfg['model'].update(path=str(snapshot), revision=None)
        (OUT / f'{arm}_resolved.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    write(OUT / 'prepared.json', {
        'checkpoint_repo': checkpoint_repo, 'snapshot': str(snapshot), 'snapshot_revision': snapshot.name,
        'source_fingerprint': source_fingerprint(),
        'resolved_configs': {a: digest(OUT / f'{a}_resolved.yaml') for a in ARMS},
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    })


def check_prepared():
    prepared = json.loads((OUT / 'prepared.json').read_text())
    require(source_fingerprint() == prepared['source_fingerprint'], 'Source/config changed since prepare')
    require({a: digest(OUT / f'{a}_resolved.yaml') for a in ARMS} == prepared['resolved_configs'],
            'Resolved configs changed since prepare')
    return prepared


def run(stage, arm, bg=False, resume=False):
    require(stage != 'calibrate' or arm in QUANT_ARMS, 'Baseline needs no calibration')
    prepared = check_prepared()
    from lerobot.utils.random_utils import set_seed
    from vla_tcs2.model_wrapper import ModelWrapper
    from vla_tcs2.quant_linear import QuantizedLinear
    from vla_tcs2.quant_matmul import QuantizedMatMul
    from vla_tcs2.calibration import calibrate
    from vla_tcs2.eval import evaluate
    from summarize import check_quant, results

    cfg = yaml.safe_load((OUT / f'{arm}_resolved.yaml').read_text())
    dest = OUT / stage / arm
    if resume and (dest / 'completed.json').exists():
        require(json.loads((dest / 'completed.json').read_text()) ==
                {'status': 'PASS', 'stage': stage, 'arm': arm}, f'Invalid completion record: {dest}')
        print(f'Already completed: {dest}')
        return
    require(not dest.exists(), f'Existing stage output; archive before retry: {dest}')
    if stage == 'smoke':
        cfg['evaluation']['env']['task_ids'] = [0]
        cfg['evaluation']['n_episodes'] = 1
    cfg['output_dir'] = str(dest)
    set_seed(cfg['calibration']['seed'] if stage == 'calibrate' else cfg['evaluation']['seed'])
    wrapper = ModelWrapper(cfg)
    model = wrapper.build(mode='raw').eval()
    modules = [m for m in model.modules() if isinstance(m, (QuantizedLinear, QuantizedMatMul))]
    depths = None
    steps = cfg['model']['overrides'].get('num_steps', 10)
    if POLICY == 'pi05':
        backbone = model.model.paligemma_with_expert
        depths = {'vlm': len(backbone.paligemma.model.language_model.layers),
                  'expert': len(backbone.gemma_expert.model.layers)}
        steps = model.config.num_inference_steps
    linear, mm = expected_ids(depths)
    require(len(modules) == len(linear) + len(mm) and {m.module_id for m in modules} == set(linear) | set(mm), 'Wrong module coverage')
    for m in modules:
        comp = m.module_id.split('.')[0]
        a_bits = activation_bits(arm, comp)
        method = 'outlier'
        if isinstance(m, QuantizedLinear):
            if cfg['quantization']['weight_quant_granularity'] == 'per_output_channel':
                method = 'outlier_channel'
            actual = (m.a_spec.name(), m.w_spec.name(), m.o_spec.name())
            expected = (f'int{a_bits}', f'int{weight_bits(arm, comp)}', 'int8')
        else:
            actual = (m.A_spec.name(), m.B_spec.name(), m.O_spec.name())
            expected = (f'int{a_bits}', f'int{a_bits}', 'int8')
        require(actual == expected and m.method == method and m.outlier_ratio == cfg['quantization']['outlier_ratio'],
                f'Wrong precision/method: {m.module_id}')
    dest.mkdir(parents=True)
    (dest / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    scale_dir = Path(cfg['quantization']['scale_dir'])
    if stage == 'calibrate':
        require(not any(scale_dir.glob('*.p')), 'Fresh independent calibration required')
        wrapper.set_mode('scale_inspection')
        calibrate(model, cfg)
        require(all(m._stat_manager is wrapper.stat_manager for m in modules), 'Stat manager binding lost')
    if arm in QUANT_ARMS:
        audit = audit_scales(modules, scale_dir)
        if stage != 'calibrate':
            calibration = OUT / 'calibrate' / arm
            require((calibration / 'completed.json').exists(), 'Calibration incomplete')
            require(audit == json.loads((calibration / 'scale_audit.json').read_text()), 'Scales changed after calibration')
        write(dest / 'scale_audit.json', audit)
    if stage != 'calibrate':
        sm = wrapper.stat_manager
        mode = 'raw' if arm == 'baseline' else 'quant_forward'
        wrapper.set_mode(mode)
        require(all(m.mode == mode for m in modules), 'Wrong runtime mode')
        if arm in QUANT_ARMS:
            sm.enable_sparsity(enable=True, chunk_size=cfg['sparsity']['chunk_size'])
            sm.configure_unit_sparsity(enable=False)
        observation = nullcontext()
        if bg:
            from vla_tcs2.stats.bit_group import observe_modules
            from vla_tcs2.stats.rtl_bit_group import RTLBitGroupCollector, _csv
            from vla_tcs2.stats.block_profile import pool
            collector = RTLBitGroupCollector(pa_values=(8,), num_steps=steps,
                                             expert_activation_bits=activation_bits(arm, "expert"))
            observation = observe_modules(modules, collector)
        with observation:
            write(dest / 'result.json', evaluate(model, cfg, dest))
        if bg:
            rows = collector.rows()
            observed = {(k[1], k[3], k[5]) for k in collector.observed_calls}
            expected = {(mid, step, role) for mid, comp in (linear | mm).items()
                        for step in ([-1] if comp == 'vlm' else range(steps))
                        for role in (['activation'] if mid in linear else ['A', 'B'])}
            require(observed == expected, 'Incomplete BG operand or denoising-step coverage')
            _csv(dest / 'bg_by_step_plane.csv', rows)
            _csv(dest / 'bg_by_layer_plane.csv', pool(rows))

        cache = {}
        if 'prefix_kv_bits' in cfg['quantization']:
            chunks = backbone.paligemma.model.language_model.quantized_prefix_writes
            require(chunks > 0, 'Evaluation never used the quantized prefix cache')
            cache = {'prefix_kv_bits': cfg['quantization']['prefix_kv_bits'], 'quantized_prefixes': chunks}
        write(dest / 'execution.json', {'arm': arm, 'mode': mode, 'linear_sites': len(linear),
              'decoder_depths': depths, 'denoising_steps': steps,
              'matmul_sites': len(mm), 'vlm_expert_backend': 'injected_eager', 'vision': 'raw',
              'prepared_sha256': digest(OUT / 'prepared.json'), 'snapshot_revision': prepared['snapshot_revision'], **cache})
        if arm in QUANT_ARMS:
            require(sm.collect_model_weight_sparsity(model) == len(linear), 'Wrong static weight coverage')
            sp = dest / 'sparsity'
            sp.mkdir()
            sm.export_quantization_manifest_csv(model, str(sp / 'quantization_manifest.csv'))
            sm.export_module_sparsity_csv(str(sp / 'module_sparsity.csv'))
            sm.export_per_layer_weight_sparsity_csv(str(sp / 'weight_sparsity_static.csv'))
            if POLICY == 'pi05':
                sm.export_workload_csv(model, str(sp / 'workload.csv'))
            sm.export_outlier_sidepath_csv(str(sp / 'outlier_sidepath.csv'))
            require(audit_scales(modules, scale_dir) == audit, 'Evaluation modified scales')
            report = check_quant(dest, cfg['evaluation']['n_episodes'], arm)
        else:
            report = results(dest, cfg['evaluation']['n_episodes'])
        write(dest / 'coverage_summary.json', report)
    write(dest / 'completed.json', {'status': 'PASS', 'stage': stage, 'arm': arm})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['preflight', 'prepare', 'calibrate', 'smoke', 'eval'])
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--resume', action='store_true', help='Skip previously completed stages')
    parser.add_argument('--bg', action='store_true', help='Collect RTL P8/BG2 activation planes during π₀.₅ rollouts')
    args = parser.parse_args()
    if args.bg and (POLICY != 'pi05' or args.arm not in QUANT_ARMS or args.stage not in ('smoke', 'eval')):
        parser.error('--bg requires a quantized π₀.₅ smoke or eval arm')
    os.chdir(ROOT)
    if args.stage == 'preflight':
        configs = load_configs()
        if MATRIX:
            for arm in QUANT_ARMS:
                q = configs[arm]['quantization']
                print(f"{arm}: VLM A8W8, prefix KV{q['prefix_kv_bits']}, "
                      f"expert A{activation_bits(arm, 'expert')}W{weight_bits(arm, 'expert')}, "
                      f"O8, {q['outlier_ratio']:.1%} protection, {q['weight_quant_granularity']} weights")
        print('PASS: matched Goal protocol and INT precision configuration')
    elif args.stage == 'prepare':
        prepare(args.resume)
    else:
        if args.arm is None:
            parser.error('--arm is required for calibrate/smoke/eval')
        run(args.stage, args.arm, args.bg, args.resume)
