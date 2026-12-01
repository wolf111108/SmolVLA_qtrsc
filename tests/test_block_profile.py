"""Phase Q: observed code pairs, episode weighting, layer selection, soft16 tile streams."""
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from vla_tcs2.stats.block_profile import BlockProfile, EpisodeCollector, layer_op, pool, verify_sample
from vla_tcs2.stats.goal_protocol import expected_ids
from vla_tcs2.stats.rtl_bit_group import count_rtl_bit_groups

path = ROOT/'experiments/2026-12-01_phaseQ_block-bg/scripts/chipds_replay.py'
spec = importlib.util.spec_from_file_location('chipds_replay', path)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


class Tensor(np.ndarray):
    """Minimal CPU view of the tensor interface used by the sample writer."""
    def detach(self):
        return self

    def float(self):
        return self.astype(np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


def tensor(value):
    return np.asarray(value).view(Tensor)


def rows_for(a):
    return count_rtl_bit_groups(a, p_values=(8,))


class ProfileTests(unittest.TestCase):
    def test_pool_and_tiling_weighted_by_counts(self):
        budget = EpisodeCollector()
        mid = 'expert.layers.0.mlp.gate_proj'
        for a, step, n in ((np.zeros((9, 2)), 0, 257), (np.ones((8, 1)), 1, 1)):
            rows = rows_for(a)
            budget._add(('expert', mid, 'denoise', step, 'unknown', 'activation'), rows)
            budget.add_work(mid, rows, n, 4)
        pooled = pool(budget.rows())
        self.assertEqual(pooled[0]['normal_pack_zero_rate'], 4/5)
        row, = [r for r in budget.work_rows() if (r['operator'],r['plane'],r['mapping'])
                == ('ALL','0','soft16_w4')]
        self.assertEqual((row['dense_issues'],row['skipped_issues']), (9,8))
        budget.add_work('expert.layer.1.qk', rows_for(np.ones((8,1))), 257, 8)
        row, = [r for r in budget.work_rows() if (r['operator'],r['plane'],r['mapping'])
                == ('qk','ALL','soft16_w4')]
        self.assertEqual((row['dense_issues'],row['skipped_issues']), (16,12))

    def test_entire_selection_and_matched_samples(self):
        linear, mm = expected_ids()
        with tempfile.TemporaryDirectory() as tmp:
            profile = BlockProfile(tmp, 5.)
            for mid in sorted(set(linear) | set(mm)):
                comp, block, op = layer_op(mid)
                step = -1 if comp == 'vlm' else 0
                phase = 'prefill' if step == -1 else 'denoise'
                ctx = dict(phase=phase, flow_step=step, generation_id=4, attention_kind='self')
                bits = 4 if mid in linear and comp == 'expert' else 8
                layer = SimpleNamespace(module_id=mid, w_spec=SimpleNamespace(bits=bits),
                                        B_spec=SimpleNamespace(bits=bits))
                for k in ('a_interval','w_interval','o_interval','A_interval','B_interval','O_interval'):
                    setattr(layer, k, 1.)
                a = np.full((9,3), int(comp == 'expert' and block == 0), dtype=np.int8)
                b = np.arange(-6,6,dtype=np.int8).reshape(3,4)
                if mid in mm:
                    # Second head differs; the archived head-0 golden must be the matched pair.
                    lhs, rhs = tensor([[a,a+2]]), tensor([[b,-b]])
                    golden = lhs.astype(np.int32) @ rhs.astype(np.int32)
                    args = dict(b_code=rhs)
                else:
                    lhs = tensor(a[None])
                    bias = tensor(np.arange(4))
                    golden = lhs.astype(np.int32) @ b.astype(np.int32) + bias
                    args = dict(w_code=tensor(b.T), bias_code=bias)
                rows = rows_for(lhs)
                profile.stats._add((comp,mid,phase,step,'self','activation' if mid in linear else 'A'), rows)
                if mid in mm:
                    profile.stats._add((comp,mid,phase,step,'self','B'), rows_for(rhs))
                profile.stats.add_work(mid, rows, 4, bits)
                with patch('vla_tcs2.stats.block_profile.get_runtime_context', return_value=ctx):
                    profile.capture(layer, a_code=lhs, normal_output=tensor(golden), **args)
            profile.finish()
            out = Path(tmp)
            selected = json.loads((out/'selection.json').read_text())['components']
            self.assertEqual(selected['vlm']['directory'], 'samples/vlm')
            self.assertEqual(selected['expert']['directory'], 'candidates/expert')
            self.assertEqual(selected['expert']['block'], 1)
            self.assertIn('gate_proj/g0', selected['expert']['failed_operator_planes'])
            self.assertEqual(len(list(out.rglob('*.npz'))),18)
            self.assertFalse((out/'first_chunk').exists())
            for comp, choice in selected.items():
                folder = out/choice['directory']
                reports = json.loads((folder/'manifest.json').read_text())['operators']
                self.assertEqual(len(reports), 9)
                for rec in reports:
                    lhs, rhs, _ = replay.checked_inputs(folder/rec['file'])
                    np.testing.assert_array_equal(rhs, b)
                    self.assertEqual(lhs.shape, (9,3))

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch not installed')
    def test_production_attention_forward_observer_and_budget(self):
        import torch
        from vla_tcs2.quant_matmul import QuantizedMatMul
        from vla_tcs2.runtime_context import CURRENT_GENERATION_ID, CURRENT_PHASE
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            writer = BlockProfile(tmp, 5.)
            phase = CURRENT_PHASE.set('prefill')
            generation = CURRENT_GENERATION_ID.set(7)
            try:
                a = torch.arange(80, dtype=torch.float32).reshape(1,2,5,8)/8
                b = torch.arange(96, dtype=torch.float32).reshape(1,2,8,6)/8
                for kind in ('qk','pv'):
                    mm = QuantizedMatMul(A_bit=8, B_bit=8, O_bit=8, outlier_ratio=.25,
                                         scale_root_str=tmp)
                    mm.set_layer_info('vlm_'+kind, 0, f'vlm.layer.0.{kind}')
                    mm.A_interval = mm.B_interval = mm.O_interval = .125
                    mm.method, mm.mode = 'outlier', 'quant_forward'
                    mm.save_scales()
                    expected = mm(a,b)
                    with writer.bind([mm]):
                        for _ in range(2):
                            self.assertTrue(torch.equal(mm(a,b), expected))
                    self.assertFalse(hasattr(mm, '_outlier_matmul_observer'))
                    verify_sample(writer.pending/'vlm'/'0'/f'{kind}.npz')
                    row, = [r for r in writer.stats.work_rows() if
                            (r['operator'],r['plane'],r['mapping']) == (kind,'ALL','logical')]
                    self.assertEqual(row['dense_issues'], 2*2*8*4)
            finally:
                CURRENT_PHASE.reset(phase)
                CURRENT_GENERATION_ID.reset(generation)

    def test_signed_w8_extrema_full_range_and_golden(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = np.arange(-128,128,dtype=np.int16).astype(np.int8).reshape(32,8)
            a = np.tile(np.array([-128,127,-1,0], np.int8), (9,8))
            bias = np.arange(8,dtype=np.int32)
            golden = a.astype(np.int32) @ b.astype(np.int32) + bias
            path = Path(tmp)/'sample.npz'
            def save(y):
                np.savez(path, a_mk=a, b_kn=b, rhs_bits=8, bias_i32=bias, normal_i32=y)
            save(golden)
            self.assertEqual(replay.checked_inputs(path)[2], ('low','high'))
            save(golden+1)
            with self.assertRaises(AssertionError):
                replay.checked_inputs(path)

    def test_padding_order_and_k_split(self):
        a = np.zeros((9,769),dtype=np.int8)
        b = np.zeros((769,257),dtype=np.int8)
        a[8,-1], b[-1,-1] = -128, -1
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertEqual(replay.write_group(folder, a,b, ('low','high'), 1), 8)
            with (folder/'tiles.csv').open() as f:
                records = list(csv.DictReader(f))
            self.assertEqual([records[-3][k] for k in ('rhs_pass','m_start','k_start','n_start')],
                             ['low','8','768','256'])
            acts = (folder/'act.mem').read_text().splitlines()
            weights = (folder/'weight.mem').read_text().splitlines()
            self.assertEqual(replay.resident_stream(folder, 1, 8, 9), 2)
            self.assertEqual((folder/'resident_weight.mem').read_text().splitlines(), weights[::2])
            self.assertEqual(acts[-1], '00'*7+'80')
            self.assertEqual(weights[-3], '00'*127+'07')
            self.assertEqual(weights[-1], '00'*127+'0f')
        af, wf = io.StringIO(), io.StringIO()
        replay.emit_tile(af,wf, np.array([[-1],[2]],np.int8), np.array([[-8,7,1]],np.int8))
        self.assertTrue(af.getvalue().endswith('02ff\n'))
        self.assertTrue(wf.getvalue().endswith('0178\n'))


if __name__ == '__main__':
    unittest.main()
