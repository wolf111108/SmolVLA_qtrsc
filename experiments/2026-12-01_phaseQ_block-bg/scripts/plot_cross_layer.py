"""Plot cross-layer BG group sparsity for unstable operators.

One figure per operator (2x2 digit planes), each panel overlaying Expert and VLM.
Data source: `by_layer_plane.csv` + `cross_layer.csv` from a block-profile run.
"""
import argparse
import csv
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

LINEAR = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}
METRIC = 'normal_pack_zero_rate'
ROLE_OF = {'linear': 'activation', 'matmul': 'A'}


def setup_font():
    for name in ('Noto Sans CJK SC', 'Noto Sans CJK JP', 'Source Han Sans SC'):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams['font.sans-serif'] = [name, 'DejaVu Sans']
            break
    else:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False


def load_series(data_dir):
    series = {}
    for row in csv.DictReader((data_dir / 'by_layer_plane.csv').open()):
        op = row['operator']
        want = ROLE_OF['linear' if op in LINEAR else 'matmul']
        if row['role'] != want:
            continue
        series[(row['component'], op, int(row['plane']), int(row['block']))] = (
            float(row[METRIC]) * 100.0)
    return series


def load_stats(data_dir):
    stats = {}
    for row in csv.DictReader((data_dir / 'cross_layer.csv').open()):
        stats.setdefault((row['component'], row['operator']), {})[int(row['plane'])] = {
            'range_pp': float(row['range_pp']),
            'median_pct': float(row['median_pct']),
            'within': row['within_tolerance'] == 'True',
        }
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', type=Path, required=True,
                    help='block-profile output directory (contains the CSVs)')
    ap.add_argument('--out-dir', type=Path, required=True, help='destination for PNGs')
    ap.add_argument('--operators', nargs='*', help='default: every operator, widest range first')
    args = ap.parse_args()

    setup_font()
    series = load_series(args.data_dir)
    stats = load_stats(args.data_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ops = args.operators or sorted(
        {op for _, op in stats},
        key=lambda o: -max(max(v['range_pp'] for v in stats[(c, o)].values())
                           for c in ('expert', 'vlm')))
    colors = {'expert': '#c0392b', 'vlm': '#1f6fb4'}
    rows = []
    for rank, op in enumerate(ops, 1):
        fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), sharex=True)
        fig.suptitle(f'{op} · 跨层 BG group 稀疏率（P=8, C=256, normal pack zero rate）\n'
                     f'单 episode 单轨迹 · Expert 最大极差 '
                     f'{max(v["range_pp"] for v in stats[("expert", op)].values()):.1f} pp'
                     f' / VLM {max(v["range_pp"] for v in stats[("vlm", op)].values()):.1f} pp',
                     fontsize=13, fontweight='bold')
        for plane, ax in zip(range(4), axes.ravel()):
            for comp in ('expert', 'vlm'):
                xs = list(range(1, 17))
                ys = [series[(comp, op, plane, x - 1)] for x in xs]
                st = stats[(comp, op)][plane]
                assert abs(statistics.median(ys) - st['median_pct']) < 1e-6, (comp, op, plane)
                flag = '' if st['within'] else ' [!]'
                ax.plot(xs, ys, marker='o', ms=3.5, lw=1.7, color=colors[comp],
                        label=f'{comp.upper()}  median {st["median_pct"]:.1f}%'
                              f'  range {st["range_pp"]:.1f} pp{flag}')
            ax.set_title(f'digit plane g{plane}', fontsize=10)
            ax.grid(alpha=0.3, ls='--', lw=0.7)
            ax.legend(fontsize=8, loc='best', framealpha=0.9)
            ax.tick_params(labelsize=8)
            ax.set_xticks(range(1, 17))
            if plane >= 2:
                ax.set_xlabel('layer index (1–16)', fontsize=9)
            if plane % 2 == 0:
                ax.set_ylabel('BG group sparsity (%)', fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        name = f'{rank:02d}_{op}.png'
        fig.savefig(args.out_dir / name, dpi=160)
        plt.close(fig)
        rows.append((name, max(v['range_pp'] for v in stats[('expert', op)].values()),
                     max(v['range_pp'] for v in stats[('vlm', op)].values())))

    print(f'{"file":<18}{"max_range_expert":>18}{"max_range_vlm":>16}')
    for name, ex, vl in rows:
        print(f'{name:<18}{ex:>18.1f}{vl:>16.1f}')


if __name__ == '__main__':
    main()
