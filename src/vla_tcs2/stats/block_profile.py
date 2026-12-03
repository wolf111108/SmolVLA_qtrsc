"""Episode-wide chipds P8 profiles and matched GEMM inputs from one rollout."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
import shutil

import numpy as np

from vla_tcs2.runtime_context import get_runtime_context
from .bit_group import observe_modules
from .goal_protocol import digest, expected_ids, require, write
from .rtl_bit_group import COUNTERS, RTLBitGroupCollector, _csv, count_rtl_bit_groups, rates


def layer_op(mid):
    parts = mid.split('.')
    return parts[0], int(parts[2]), parts[-1]


def pool(rows):
    """Pool integer event counts across steps, calls and attention kinds."""
    buckets = defaultdict(lambda: dict.fromkeys(COUNTERS, 0))
    for row in rows:
        comp, block, op = layer_op(row['module_id'])
        counts = buckets[comp, block, op, row['role'], row['level']]
        for name in COUNTERS:
            counts[name] += row[name]
    return [rates(dict(component=c, block=b, operator=op, role=r, plane=g, p=8, **v))
            for (c, b, op, r, g), v in sorted(buckets.items())]


def compare_layers(rows, tolerance_pp):
    """Compare corresponding LHS planes with equal weight per operator and plane."""
    groups = defaultdict(dict)
    for row in rows:
        if row['role'] in ('activation', 'A'):
            groups[row['component'], row['operator'], row['plane']][row['block']] = (
                100 * row['normal_pack_zero_rate'])
    distances = defaultdict(lambda: defaultdict(list))
    comparisons = []
    for (component, op, plane), values in sorted(groups.items()):
        median = float(np.median(list(values.values())))
        lo, hi = min(values.values()), max(values.values())
        comparisons.append(dict(component=component, operator=op, plane=plane,
                                layers=len(values), min_pct=lo, median_pct=median, max_pct=hi,
                                range_pp=hi-lo, within_tolerance=hi-lo <= tolerance_pp,
                                min_layer=min(values, key=values.get), max_layer=max(values, key=values.get)))
        for block, value in values.items():
            distances[component][block].append(abs(value-median))
    selections = {}
    for comp, blocks in distances.items():
        checks = [row for row in comparisons if row['component'] == comp]
        require(all(len(errors) == len(checks) for errors in blocks.values()),
                f'Incomplete operator/plane vector for {comp}')
        scores = {b: (float(np.mean(errors)), max(errors), b) for b, errors in blocks.items()}
        best = min(scores, key=scores.get)
        failed = [f"{row['operator']}/g{row['plane']}" for row in checks if not row['within_tolerance']]
        selections[comp] = dict(block=best, hypothesis_supported=not failed,
                                failed_operator_planes=failed, compared_planes=len(checks),
                                mean_deviation_pp=scores[best][0], max_deviation_pp=scores[best][1],
                                ranking=[dict(block=b, mean_deviation_pp=scores[b][0],
                                              max_deviation_pp=scores[b][1]) for b in sorted(scores, key=scores.get)])
    return comparisons, selections


def matrix(tensor, bits, *, vector=False):
    """First batch/head only; observe FP32-valued integer codes before modifying any tensor."""
    if not vector:
        tensor = tensor[(0,) * (tensor.ndim - 2)]
    x = tensor.detach().float().cpu().numpy()
    lim = 1 << (bits - 1)
    require(x.size and np.isfinite(x).all() and np.array_equal(x, np.rint(x))
            and float(x.min()) >= -lim and float(x.max()) < lim, f'Invalid INT{bits} sample')
    return x.astype(np.int32 if bits == 32 else np.int8)


def verify_sample(path):
    """FP64 exactly represents every integer product/prefix for these bounded dot products."""
    with np.load(path, allow_pickle=False) as z:
        a, b = z['a_mk'], z['b_kn']
        require(a.ndim == b.ndim == 2 and a.shape[1] == b.shape[0], 'Invalid GEMM axes')
        require(a.dtype == b.dtype == np.int8, 'Invalid operand storage')
        bits = int(z['rhs_bits'])
        require(bits in (4, 8) and b.min() >= -(1 << (bits-1)) and b.max() < 1 << (bits-1),
                'RHS exceeds declared precision')
        reference = a.astype(np.float64) @ b.astype(np.float64)
        reference += z['bias_i32']
        np.testing.assert_array_equal(reference, z['normal_i32'])
        return [row['normal_zero_packs'] / row['total_packs']
                for row in count_rtl_bit_groups(a, p_values=(8,))]


class EpisodeCollector(RTLBitGroupCollector):
    """Count issue opportunities across all observed output-channel tiles."""
    def __init__(self, num_steps=10):
        super().__init__(pa_values=(8,), num_steps=num_steps)
        self.pending_lhs = {}
        self.issue_counts = defaultdict(lambda: [0, 0])

    def __call__(self, layer, role, code, protected):
        rows = super().__call__(layer, role, code, protected)
        mid = layer.module_id
        if role == 'A':
            require(mid not in self.pending_lhs, f'Unpaired attention A at {mid}')
            self.pending_lhs[mid] = rows
            return
        if role == 'B':
            rows = self.pending_lhs.pop(mid)
            n, bits = code.shape[-1], layer.B_spec.bits
        else:
            n, bits = layer.weight.shape[0], layer.w_spec.bits
        self.add_work(mid, rows, n, bits)

    def add_work(self, mid, rows, n, bits):
        comp, _, op = layer_op(mid)
        tiles = (n + 255) // 256
        for row in rows:
            for scope in (op, 'ALL'):
                for plane in (row['level'], 'ALL'):
                    for mapping, passes in (('logical', 1), ('soft16_w4', bits // 4)):
                        totals = self.issue_counts[comp, scope, str(plane), mapping]
                        totals[0] += row['total_packs'] * tiles * passes
                        totals[1] += row['normal_zero_packs'] * tiles * passes

    def work_rows(self):
        require(not self.pending_lhs, 'Incomplete QK/PV A/B pair')
        return [dict(component=c, operator=op, plane=g, mapping=m, dense_issues=d,
                     skipped_issues=z, issued_after_skip=d-z, skip_fraction=z/d)
                for (c, op, g, m), (d, z) in sorted(self.issue_counts.items())]


class BlockProfile:
    def __init__(self, out, tolerance_pp, *, sites=None, num_steps=10):
        self.out = Path(out)
        self.tolerance_pp = tolerance_pp
        self.linear, self.mm = expected_ids() if sites is None else sites
        self.stats = EpisodeCollector(num_steps=num_steps)
        self.pending = self.out / 'first_chunk'
        self.pending.mkdir()
        self.samples = {}
        self.generation = None

    @contextmanager
    def bind(self, modules):
        from vla_tcs2.hardware.quant_observer import bind_module_observer
        with ExitStack() as stack:
            stack.enter_context(observe_modules(modules, self.stats))
            for layer in modules:
                attribute = ('_outlier_linear_observer' if layer.module_id in self.linear
                             else '_outlier_matmul_observer')
                stack.enter_context(bind_module_observer(layer, attribute, self.capture))
            yield

    def capture(self, layer, *, a_code, normal_output, w_code=None, b_code=None,
                bias_code=None, **unused):
        mid = layer.module_id
        comp, block, op = layer_op(mid)
        ctx = get_runtime_context()
        generation = ctx['generation_id']
        require(generation >= 0, f'Missing generation ID at {mid}')
        if self.generation is None:
            self.generation = generation
        if generation != self.generation or ctx['flow_step'] != (-1 if comp == 'vlm' else 0):
            return
        is_linear = w_code is not None
        bits = layer.w_spec.bits if is_linear else layer.B_spec.bits
        rhs = w_code if is_linear else b_code
        a = matrix(a_code, 8)
        b = matrix(rhs, bits)
        if is_linear:
            b = b.T
        normal = matrix(normal_output, 32)
        bias = np.zeros(b.shape[1], dtype=np.int32) if bias_code is None else matrix(bias_code, 32, vector=True)
        require(bias.shape == (b.shape[1],) and a.shape[1] == b.shape[0]
                and normal.shape == (a.shape[0], b.shape[1]), f'Invalid GEMM shapes at {mid}')
        directory = self.pending / comp / str(block)
        directory.mkdir(parents=True, exist_ok=True)
        # Uncompressed transient files: no re-quantization or second rollout to pick the block.
        np.savez(directory / f'{op}.npz', a_mk=a, b_kn=np.ascontiguousarray(b), rhs_bits=np.int8(bits),
                 bias_i32=bias, normal_i32=normal)
        scales = ('a_interval', 'w_interval', 'o_interval') if is_linear else ('A_interval','B_interval','O_interval')
        self.samples[mid] = dict(module_id=mid, operator=op, **ctx, lhs_shape=list(a_code.shape),
                                 rhs_source_shape=list(rhs.shape), m=a.shape[0], k=a.shape[1], n=b.shape[1],
                                 rhs_kind='linear_weight' if is_linear else ('K_transposed' if op == 'qk' else 'V'),
                                 rhs_bits=bits, has_bias=bias_code is not None,
                                 scales={key: float(getattr(layer, key)) for key in scales})
        # Restore the inexpensive production path for subsequent calls at this site.
        setattr(layer, '_outlier_linear_observer' if is_linear else '_outlier_matmul_observer', None)

    def finish(self):
        require(set(self.samples) == set(self.linear) | set(self.mm), 'First chunk did not cover every sample site')
        detail = self.stats.rows()
        pooled = pool(detail)
        comparisons, selection = compare_layers(pooled, self.tolerance_pp)
        require(len(comparisons) == 2 * 9 * 4, 'Expected nine GEMMs and four planes per component')
        _csv(self.out / 'by_step_plane.csv', detail)
        _csv(self.out / 'by_layer_plane.csv', pooled)
        _csv(self.out / 'cross_layer.csv', comparisons)
        budget = self.stats.work_rows()
        _csv(self.out / 'issue_budget.csv', budget)
        lines = ['# 单 episode 跨层 BG 分布', '',
                 f'同名算子各平面的最大层间差阈值：{self.tolerance_pp:g} 个百分点。', '']
        index = {(r['component'], r['block'], r['operator'], r['plane']): r['normal_pack_zero_rate']
                 for r in pooled if r['role'] in ('activation','A')}
        for comp, result in selection.items():
            total = next(r for r in budget if (r['component'], r['operator'], r['plane'], r['mapping'])
                         == (comp, 'ALL', 'ALL', 'soft16_w4'))
            lines.append(f"- {comp}（soft16 W4 映射）：可省 {total['skipped_issues']:,} / "
                         f"{total['dense_issues']:,} 次 digit 发射（{total['skip_fraction']:.2%}）。")
            block = result['block']
            group = 'samples' if result['hypothesis_supported'] else 'candidates'
            directory = self.pending / comp / str(block)
            records = []
            for mid, info in sorted(self.samples.items()):
                if layer_op(mid)[:2] != (comp, block):
                    continue
                op = info['operator']
                name = op + '.npz'
                fraction = verify_sample(directory / name)
                records.append(dict(**info, file=name, sha256=digest(directory / name),
                                    sample_lhs_skip=fraction,
                                    episode_lhs_skip=[index[comp,block,op,g] for g in range(4)]))
            target = self.out / group / comp
            target.parent.mkdir(exist_ok=True)
            directory.rename(target)
            write(target / 'manifest.json', dict(schema_version=1, component=comp, block=block,
                  hypothesis_supported=result['hypothesis_supported'], sample_batch=0, sample_head=0,
                  output_scope='normal integer GEMM plus bias before dequantization and FP outliers',
                  selection_metric='LHS hardware pack zero rate; equal weight for each of 9 x 4 features',
                  operators=records))
            result['directory'] = str(target.relative_to(self.out))
            lines.append(f"- {comp}：block {block}，{result['compared_planes']-len(result['failed_operator_planes'])}"
                         f"/{result['compared_planes']} 项通过；样本见 {result['directory']}/manifest.json。")
        write(self.out / 'selection.json', dict(tolerance_pp=self.tolerance_pp, components=selection))
        (self.out / 'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
        shutil.rmtree(self.pending)
