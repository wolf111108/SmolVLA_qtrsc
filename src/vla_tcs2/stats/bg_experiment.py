"""One-episode Goal runner for the Phase N/O bit groups and Phase P input capture."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess

import yaml

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'experiments/2026-11-09_phaseL_int8-goal'
PHASE_O = ROOT / 'experiments/2026-11-12_phaseO_rtl-bg-aw-sweep'
from vla_tcs2.stats.goal_protocol import expected_ids, require, digest, write, audit_scales
from vla_tcs2.stats.bit_group import BitGroupCollector, P_VALUES, observe_modules
from vla_tcs2.stats.rtl_bit_group import PA_PW_PAIRS, RTLBitGroupCollector

RTL_PROBE = {
    'encoding': 'rtl_bipolar_lsb_compensated', 'storage_bits': 8,
    'activation_group_bits': [2], 'weight_group_bits': [2, 4],
    'pa_pw_pairs': [list(pair) for pair in PA_PW_PAIRS],
    'weight_padding': 'sign_extend_to_8',
    'weight_scope': 'static_linear_full_quantized_no_dynamic_outlier_mask',
}


def load_config(experiment, protocol):
    cfg = yaml.safe_load((experiment / 'configs/a8w4_expert_task0.yaml').read_text())
    old = yaml.safe_load((BASE / 'configs/a8w4_expert.yaml').read_text())
    normalized = json.loads(json.dumps(cfg))
    probe = normalized.pop('bit_group_probe')
    require(protocol in ('magnitude', 'rtl'), 'Unknown BG protocol')
    expected = ({'p_values': list(P_VALUES), 'magnitude_bits': 8, 'group_bits': 2}
                if protocol == 'magnitude' else RTL_PROBE)
    require(probe == expected, 'Wrong BG protocol')
    require(cfg['evaluation']['env']['task_ids'] == [0] and cfg['evaluation']['n_episodes'] == 1,
            'Expected one Goal task / episode')
    for value in (normalized, old):
        value.pop('output_dir')
        value['quantization'].pop('scale_dir')
        value['sparsity']['enabled'] = False
        value['evaluation']['env']['task_ids'] = [0]
        value['evaluation']['n_episodes'] = 1
    require(normalized == old, 'Quantization/model/calibration changed from latest INT experiment')
    return cfg


def load_capture_config(experiment, layer_index):
    cfg = load_config(PHASE_O, 'rtl')
    del cfg['bit_group_probe']
    capture = yaml.safe_load((experiment / 'configs/capture.yaml').read_text())
    if layer_index is not None:
        capture['module_id'] = f'expert.layers.{layer_index}.mlp.gate_proj'
    gates = {f'expert.layers.{i}.mlp.gate_proj' for i in range(16)}
    require(capture['module_id'] in gates, 'Expected one Expert gate_proj')
    require(capture['action_chunk_index'] == 0 and capture['denoise_steps'] == 10
            and cfg['model']['overrides']['num_steps'] == capture['denoise_steps'],
            'Expected the first action chunk with ten denoising steps')
    evaluation = cfg['evaluation']
    require(evaluation['env']['type'] == 'libero' and evaluation['env']['task'] == 'libero_goal'
            and evaluation['seed'] == 1000 and evaluation['batch_size'] == 1,
            'Expected one LIBERO Goal rollout with seed 1000 and batch size 1')
    cfg['output_dir'] = f'outputs/{experiment.name}'
    cfg['quantization']['scale_dir'] = f'scales/{experiment.name}'
    cfg['input_capture'] = capture
    return cfg


def check_environment():
    import torch
    import lerobot
    import libero
    import huggingface_hub
    require(torch.cuda.is_available(), 'A CUDA GPU and the smolvla_eval environment are required')
    return {name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'huggingface_hub')}


def validate_reuse(previous, cfg):
    """Accept only the matching, completed Phase L calibration with its audit."""
    previous = previous.resolve()
    done = previous / 'calibrate/a8w4_expert'
    prepared = json.loads((previous / 'prepared.json').read_text())
    require(json.loads((done / 'completed.json').read_text()) ==
            {'status': 'PASS', 'stage': 'calibrate', 'arm': 'a8w4_expert'}, 'Incomplete calibration')
    old = yaml.safe_load((done / 'config.yaml').read_text())
    require(prepared['snapshot_revision'] == cfg['model']['revision'], 'Checkpoint revision mismatch')
    require(old['model']['overrides'] == cfg['model']['overrides'], 'Model override mismatch')
    require(old['calibration'] == cfg['calibration'], 'Calibration protocol mismatch')
    for field in ('vision', 'connector', 'linear', 'qk_matmul', 'pv_matmul', 'method',
                  'outlier_ratio', 'matmul_scale_granularity', 'linear_scale_granularity',
                  'weight_quant_granularity', 'weight_group_size', 'quantize_matmul'):
        require(old['quantization'][field] == cfg['quantization'][field], f'Quantization mismatch: {field}')
    # Check the code that actually generates scales. quant_methods.py only runs
    # in quant_forward; calibration and quantization numerics remain unchanged.
    for relative in ('calibration.py', 'model_wrapper.py', 'quant_linear.py', 'quant_matmul.py',
                     'quant/scale_methods.py', 'quant/quant_spec.py', 'quant/utils.py', 'quant/stat_manager.py'):
        path = f'src/vla_tcs2/{relative}'
        require(prepared['source_fingerprint'][path] == digest(ROOT / path), f'Calibration source changed: {path}')
    lerobot_files = {path: sha for path, sha in prepared['source_fingerprint'].items()
                     if path.startswith('lerobot_current/src/')}
    require(lerobot_files, 'Missing LeRobot calibration source fingerprint')
    for path, sha in lerobot_files.items():
        require((ROOT / path).is_file() and digest(ROOT / path) == sha, f'LeRobot source changed: {path}')
    source = Path(old['quantization']['scale_dir'])
    if not source.is_absolute():
        source = ROOT / source
    entries = json.loads((done / 'scale_audit.json').read_text())
    require(len(entries) == 864 and len({x['file'] for x in entries}) == 864, 'Expected 864 scales')
    for item in entries:
        require(Path(item['file']).name == item['file'], 'Invalid scale filename')
        require(digest(source / item['file']) == item['sha256'], 'Scale audit hash mismatch')
    return source, entries


def check_coverage(collector, *, static_weights=True):
    linear, mm = expected_ids()
    expected = set()
    for mid in linear | mm:
        comp = mid.split('.')[0]
        for step in ([-1] if comp == 'vlm' else range(10)):
            for role in (['activation'] if mid in linear else ['A', 'B']):
                expected.add((mid, 'prefill' if comp == 'vlm' else 'denoise', step, role))
    observed = {(key[1], key[2], key[3], key[5]) for key in collector.observed_calls}
    require(observed == expected, f'Activation coverage mismatch: missing={sorted(expected-observed)}, extra={sorted(observed-expected)}')
    report = {'sites': len(linear) + len(mm), 'runtime_role_keys': len(observed),
            'calls': sum(collector.observed_calls.values()),
            'shapes': [{'module_id': k[1], 'phase': k[2], 'flow_step': k[3], 'role': k[5],
                        'shapes': sorted(v)} for k, v in sorted(collector.shapes.items())]}
    if static_weights and isinstance(collector, RTLBitGroupCollector):
        require(set(collector.weight_manifest) == set(linear), 'Static weight coverage must be exactly 224 Linear sites')
        report['static_weight_sites'] = len(collector.weight_manifest)
        report['pa_pw_pairs'] = [list(x) for x in PA_PW_PAIRS]
    return report


def run(args, experiment, protocol):
    capture_inputs = protocol == 'expert-capture'
    block_profile = protocol == 'block-profile'
    if block_profile:
        from vla_tcs2.stats.block_profile import BlockProfile
        cfg = load_config(PHASE_O, 'rtl')
        cfg['output_dir'] = f'outputs/{experiment.name}'
        cfg['bit_group_probe'] = {'encoding': 'rtl_bipolar_lsb_compensated', 'p': 8,
                                  'group_bits': 2, 'tolerance_pp': args.tolerance_pp,
                                  'sample_chunk': 0, 'expert_sample_step': 0}
        require(0 <= args.tolerance_pp <= 100, 'Expected tolerance in [0,100] percentage points')
    elif capture_inputs:
        cfg = load_capture_config(experiment, args.layer_index)
    else:
        cfg = load_config(experiment, protocol)
    if args.preflight:
        if capture_inputs:
            print(f"PASS (configuration): Goal task 0, seed 1000, first chunk, "
                  f"steps 0..9, {cfg['input_capture']['module_id']}")
            return
        print(f'PASS: {protocol} BG protocol, A8W8O8/A8W4O8, QK/PV INT8, Goal task 0 x 1 episode')
        if block_profile:
            print(f'P8/C256, BG2 x 4 planes, 16 blocks x 9 GEMMs per component; threshold {args.tolerance_pp:g} pp')
        if protocol == 'rtl':
            print('pa/pw: ' + ', '.join(f'{a}/{w}' for a, w in PA_PW_PAIRS))
        return
    versions = check_environment()  # Fail before downloading or creating outputs.
    if args.check_env:
        print(json.dumps(versions, indent=2))
        return
    from huggingface_hub import snapshot_download
    from lerobot.utils.random_utils import set_seed
    from vla_tcs2.model_wrapper import ModelWrapper
    from vla_tcs2.quant_linear import QuantizedLinear
    from vla_tcs2.quant_matmul import QuantizedMatMul
    from vla_tcs2.calibration import calibrate
    from vla_tcs2.eval import evaluate

    previous = args.reuse_from or ROOT / 'outputs/2026-11-09_phaseL_int8-goal'
    reuse = None
    if not args.fresh_calibration and (args.reuse_from or (previous / 'calibrate/a8w4_expert/completed.json').exists()):
        reuse = validate_reuse(previous, cfg)
    out = (args.output_dir or ROOT / cfg['output_dir']).resolve()
    require(not out.exists(), f'Output exists; choose --output-dir for a new run: {out}')
    snapshot = Path(snapshot_download(repo_id=cfg['model']['path'], revision=cfg['model']['revision'])).resolve()
    require(snapshot.name == cfg['model']['revision'], 'Checkpoint revision mismatch')
    cfg['model'].update(path=str(snapshot), revision=None)
    scale_dir = out / 'scales'
    cfg['quantization']['scale_dir'] = str(scale_dir)
    cfg['quantization']['calibration_policy'] = {'default': 'reuse' if reuse else 'recalibrate'}
    cfg['output_dir'] = str(out)
    out.mkdir(parents=True)
    scale_dir.mkdir()
    if reuse:
        for item in reuse[1]:
            shutil.copy2(reuse[0] / item['file'], scale_dir / item['file'])
    (out / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    source_files = (sorted((ROOT / 'src').rglob('*.py')) + sorted((experiment / 'scripts').glob('*'))
                    + sorted((BASE / 'scripts').glob('*.py'))
                    + sorted((ROOT / 'lerobot_current/src').rglob('*.py')))
    if capture_inputs:
        source_files += [experiment / 'configs/capture.yaml', PHASE_O / 'configs/a8w4_expert_task0.yaml']
    if block_profile:
        source_files += [PHASE_O / 'configs/a8w4_expert_task0.yaml']
    meta = {'status': 'running', 'versions': versions, 'snapshot_revision': snapshot.name,
            'calibration': 'validated Phase L reuse' if reuse else 'fresh, matched 8 demonstrations',
            'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'source_hashes': {str(p.relative_to(ROOT)): digest(p) for p in source_files if p.is_file()},
            'config_sha256': digest(out / 'config.yaml'), 'probe_protocol': protocol,
            'probe': cfg['input_capture' if capture_inputs else 'bit_group_probe']}
    write(out / 'execution.json', meta)
    try:
        set_seed(cfg['calibration']['seed'])
        wrapper = ModelWrapper(cfg)
        model = wrapper.build(mode='raw').eval()
        modules = [m for m in model.modules() if isinstance(m, (QuantizedLinear, QuantizedMatMul))]
        linear, mm = expected_ids()
        require(len(modules) == 288 and {m.module_id for m in modules} == set(linear) | set(mm), 'Wrong model coverage')
        for m in modules:
            expected_w = 'int4' if m.module_id.startswith('expert.') else 'int8'
            actual = ((m.a_spec.name(), m.w_spec.name(), m.o_spec.name()) if isinstance(m, QuantizedLinear)
                      else (m.A_spec.name(), m.B_spec.name(), m.O_spec.name()))
            expected = ('int8', expected_w, 'int8') if isinstance(m, QuantizedLinear) else ('int8',)*3
            require(actual == expected and m.method == 'outlier' and m.outlier_ratio == 0.01,
                    f'Wrong precision/method: {m.module_id}')
        if not reuse:
            wrapper.set_mode('scale_inspection')
            calibrate(model, cfg)
        audit = audit_scales(modules, scale_dir)
        if reuse:
            require(audit == reuse[1], 'Copied scale audit differs')
        write(out / 'scale_audit.json', audit)
        wrapper.set_mode('quant_forward')
        require(all(m.mode == 'quant_forward' for m in modules), 'Wrong runtime mode')
        model.reset()
        if block_profile:
            profile = BlockProfile(out, args.tolerance_pp)
            observation = profile.bind(modules)
        elif capture_inputs:
            from vla_tcs2.hardware.paper.expert_linear_capture import ExpertLinearCapture
            from vla_tcs2.hardware.paper.verify_expert_capture import verify_trace
            from vla_tcs2.hardware.quant_observer import observe_outlier_linear

            capture = cfg['input_capture']
            mid = capture['module_id']
            target, = [m for m in modules if isinstance(m, QuantizedLinear) and m.module_id == mid]
            collector = ExpertLinearCapture(out / 'trace', mid, steps=capture['denoise_steps'])
            observation = observe_outlier_linear(target, collector.observe)
        else:
            collector = (BitGroupCollector(cfg['bit_group_probe']['p_values']) if protocol == 'magnitude'
                         else RTLBitGroupCollector())
            if protocol == 'rtl':
                collector.collect_weights(modules)
                require(set(collector.weight_manifest) == set(linear), 'Missing static weights')
            observation = observe_modules(modules, collector)
        with observation:
            result = evaluate(model, cfg, out / 'eval')
        require(result['overall']['n_episodes'] == 1, 'Expected exactly one episode')
        require(audit_scales(modules, scale_dir) == audit, 'Runtime changed scales')
        if block_profile:
            write(out / 'coverage.json', check_coverage(profile.stats, static_weights=False))
            profile.finish()
        elif capture_inputs:
            collector.finish()
            write(out / 'verification.json', verify_trace(out / 'trace'))
        else:
            coverage = check_coverage(collector)
            collector.export(out / 'bit_groups')
            write(out / 'coverage.json', coverage)
        meta['status'] = 'PASS'
        write(out / 'execution.json', meta)
        write(out / 'completed.json', {'status': 'PASS'})
        if block_profile:
            print((out / 'summary.md').read_text())
        elif capture_inputs:
            print(f"Captured {mid} in {out / 'trace/manifest.json'}")
        else:
            print((out / 'bit_groups/summary.md').read_text())
    except Exception as exc:
        write(out / 'execution.json', dict(meta, status='failed', error=str(exc)))
        raise


def main(experiment, protocol, argv=None):
    experiment = Path(experiment).resolve()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preflight', action='store_true', help='CPU-only configuration check')
    mode.add_argument('--check-env', action='store_true', help='Check CUDA / model environment only')
    parser.add_argument('--output-dir', type=Path)
    if protocol == 'block-profile':
        parser.add_argument('--tolerance-pp', type=float, default=5.0,
                            help='Allowed across-layer range for each operator/plane, in percentage points')
    if protocol == 'expert-capture':
        parser.add_argument('--layer-index', type=int, choices=range(16),
                            help='Expert gate_proj layer index (default from capture.yaml)')
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument('--reuse-from', type=Path, help='Completed Phase L output root with matching scales/audit')
    calibration.add_argument('--fresh-calibration', action='store_true')
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ['VLA_TENSOR_DUMP_DIR'] = ''
    run(args, experiment, protocol)
