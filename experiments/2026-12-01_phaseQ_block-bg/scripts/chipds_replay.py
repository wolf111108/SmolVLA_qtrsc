"""Replay one captured GEMM on chipds v2 soft16 (P8/C256, K <= 768)."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


def rhs_pass(b, name):
    if name == 'low':
        return (b & 15) - 8
    if name == 'high':
        return b >> 4
    return b


def checked_inputs(sample):
    with np.load(sample, allow_pickle=False) as z:
        a, b, bits = z['a_mk'], z['b_kn'], int(z['rhs_bits'])
        bias, normal = z['bias_i32'], z['normal_i32']
    if (a.dtype != np.int8 or b.dtype != np.int8 or a.ndim != 2 or b.ndim != 2
            or a.shape[1] != b.shape[0] or min(*a.shape, *b.shape) <= 0 or bits not in (4, 8)
            or bias.shape != (b.shape[1],) or normal.shape != (a.shape[0], b.shape[1])
            or bias.dtype != np.int32 or normal.dtype != np.int32):
        raise ValueError('Invalid Phase Q integer GEMM')
    af = a.astype(np.float64)
    passes = ('w4',) if bits == 4 else ('low', 'high')
    # Exact integer dot products in FP64. Check the same signed W4 mapping used by RTL.
    result = np.zeros(normal.shape, np.float64)
    for name in passes:
        w = rhs_pass(b, name)
        if w.min() < -8 or w.max() > 7:
            raise ValueError('Invalid signed W4 pass')
        result += (16 if name == 'high' else 1) * (af @ w.astype(np.float64))
    if bits == 8:
        result += 8 * af.sum(axis=1, keepdims=True)
    np.testing.assert_array_equal(result + bias, normal)
    return a, b, passes


def emit_tile(af, wf, a, b):
    m, k = a.shape
    n = b.shape[1]
    acts = np.zeros((k, 8), dtype=np.int8)
    weights = np.zeros((k, 256), dtype=np.int8)
    acts[:, :m], weights[:, :n] = a.T, b
    nibbles = weights.view(np.uint8) & 15
    packed = nibbles[:, ::2] | (nibbles[:, 1::2] << 4)
    for stream, data in ((af, acts), (wf, packed)):
        stream.writelines(row.tobytes().hex() + '\n' for row in data[:, ::-1])


def write_group(folder, a, b, passes, k):
    m, full_k = a.shape
    n = b.shape[1]
    count = 0
    with (folder/'act.mem').open('w') as af, (folder/'weight.mem').open('w', newline='\n') as wf, (
            folder/'tiles.csv').open('w', newline='') as tf:
        writer = csv.writer(tf)
        writer.writerow(('tile', 'rhs_pass', 'm_start', 'k_start', 'n_start', 'valid_m', 'valid_k', 'valid_n'))
        for ko in range(0, full_k, 768):
            if min(768, full_k-ko) != k:
                continue
            for no in range(0, n, 256):
                rhs = b[ko:ko+k, no:no+256]
                for name in passes:
                    w = rhs_pass(rhs, name)
                    for mo in range(0, m, 8):
                        lhs = a[mo:mo+8, ko:ko+k]
                        emit_tile(af, wf, lhs, w)
                        writer.writerow((count, name, mo, ko, no, lhs.shape[0], k, rhs.shape[1]))
                        count += 1
    return count


def resident_stream(folder, k, tiles, m):
    """Largest equal-sized group of M tiles that fits one chipds IA half-bank."""
    mtiles = (m+7)//8
    limit = min(mtiles, 1024//((k+15)//16))
    reuse = max(i for i in range(1, limit+1) if mtiles % i == 0)
    # weight.mem stays expanded for chipds make_reference. RTL reads one W per group.
    with (folder/'weight.mem').open('rb') as src, (folder/'resident_weight.mem').open('wb') as dst:
        for i in range(0, tiles, reuse):
            data = src.read(k*257)  # 256 hex digits and LF per 256-channel row
            if len(data) != k*257:
                raise ValueError('short W stream')
            dst.write(data)
            for _ in range(reuse-1):
                if src.read(len(data)) != data:
                    raise ValueError('W changed inside resident group')
        if src.read(1):
            raise ValueError('surplus W stream')
    return reuse


def simulate(folder, k, tiles, dense, issued, reuse, args):
    from measure import command, compile_replay, plusargs
    cmd = compile_replay(folder, k, 64, args.sim, ia_window=args.ia_window, snapshot=args.snapshot)
    cycles = {}
    for index, (mode, expect) in enumerate((('dense', dense), ('skip', issued))):
        dest = folder/mode
        dest.mkdir()
        for file in ('act.mem', 'weight.mem', 'plane.mem'):
            source = 'resident_weight.mem' if file == 'weight.mem' and args.weight_resident else file
            (dest/file).symlink_to(folder/source)
        command([*cmd, *plusargs(tiles, index, expect, args.gbps), f'+reuse_tiles={reuse}'], dest, dest/'rtl.log')
        if 'BW_PASS' not in (dest/'rtl.log').read_text().splitlines():
            raise ValueError(f'RTL scoreboard failed in {dest}')
        start, end, observed, *_, writes = map(int, (dest/'metrics.txt').read_text().split())
        if observed != expect or writes != k*(tiles//reuse) or end <= start:
            raise ValueError(f'RTL counters do not match in {dest}')
        cycles[mode] = end-start
    return cycles


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sample', type=Path, required=True)
    ap.add_argument('--chipds', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--sim', choices=('vcs', 'iverilog'), default='vcs')
    ap.add_argument('--gbps', type=int, default=16)
    ap.add_argument('--prepare-only', action='store_true', help='write streams and chipds reference without RTL')
    ap.add_argument('--weight-resident', action='store_true', help='reuse each RHS across M tiles in one IA half-bank')
    ap.add_argument('--ia-window', action=argparse.BooleanOptionalAction, default=True,
                    help='use the 128-byte IA window write port (default)')
    ap.add_argument('--snapshot', action=argparse.BooleanOptionalAction, default=True,
                    help='overlap compute and drain using accumulator snapshots (default)')
    args = ap.parse_args(argv)
    soft16 = args.chipds.resolve()/'v2/sim/soft16'
    if not (soft16/'run.py').is_file() or not (soft16/'tb_stream.sv').is_file() or args.gbps < 1:
        ap.error('Expected chipds soft16 checkout and positive --gbps')
    if args.weight_resident and not args.ia_window:
        ap.error('--weight-resident requires the IA window write port')
    sys.path.insert(0, str(soft16))
    from run import make_reference
    a, b, passes = checked_inputs(args.sample)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    summary = dict(sample=str(args.sample.resolve()), shape_mkn=[*a.shape, b.shape[1]],
                   rhs_passes=passes, simulated=not args.prepare_only, input_gbps=args.gbps,
                   snapshot=args.snapshot, ia_window=args.ia_window, weight_resident=args.weight_resident, groups=[])
    full_k = a.shape[1]
    widths = sorted({min(768, full_k-ko) for ko in range(0, full_k, 768)}, reverse=True)
    for k in widths:
        folder = out/f'k{k}'
        folder.mkdir()
        tiles = write_group(folder, a, b, passes, k)
        dense = 4*k*tiles
        issued = make_reference(folder, k, tiles, lanes=64)
        reuse = resident_stream(folder, k, tiles, a.shape[0]) if args.weight_resident else 1
        row = dict(k=k, tiles=tiles, reuse_tiles=reuse, dense_issues=dense, skip_issues=issued)
        if not args.prepare_only:
            row['cycles'] = simulate(folder, k, tiles, dense, issued, reuse, args)
        summary['groups'].append(row)
    groups = summary['groups']
    summary['issue_skip_fraction'] = 1 - sum(r['skip_issues'] for r in groups)/sum(r['dense_issues'] for r in groups)
    if not args.prepare_only:
        cycles = {m: sum(r['cycles'][m] for r in groups) for m in ('dense','skip')}
        summary.update(cycles=cycles, speedup=cycles['dense']/cycles['skip'])
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
