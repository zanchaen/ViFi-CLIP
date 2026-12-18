"""Compare per-video predictions of baseline, experiment 2 and motion flow (4-shot, seed 1024),
forward and reverse playback. Reads results/<model>/predictions[_reverse].csv written by
tools/export_predictions.py.

Usage: python analysis/compare_reverse.py <results dir> | tee <results dir>/compare_reverse.txt
"""
import sys

import pandas as pd

B = sys.argv[1] if len(sys.argv) > 1 else 'results'
M = {'baseline': 'baseline_4shot_seed1024', 'exp2': 'exp2_4shot_seed1024', 'flow': 'flow_4shot_seed1024'}
d = {k: pd.read_csv(f'{B}/{v}/predictions.csv') for k, v in M.items()}
r = {k: pd.read_csv(f'{B}/{v}/predictions_reverse.csv') for k, v in M.items()}

print('== 1. overall top-1: forward / reverse')
for k in M:
    print(f'{k:9s} {100 * d[k].correct.mean():.2f} / {100 * r[k].correct.mean():.2f}')

T = ['stand', 'sit', 'throw', 'run', 'walk', 'jump', 'fall floor', 'clap', 'wave', 'dive']
print('\n== 2. motion classes, forward')
print(pd.DataFrame({k: 100 * d[k].groupby('label').correct.mean() for k in M}).loc[T].round(1))
print('\n== 3. motion classes, reverse')
print(pd.DataFrame({k: 100 * r[k].groupby('label').correct.mean() for k in M}).loc[T].round(1))


def gain_loss(a, b, name):
    x = pd.DataFrame({'label': d[a].label, 'gain': (d[a].correct == 0) & (d[b].correct == 1),
                      'loss': (d[a].correct == 1) & (d[b].correct == 0)})
    print(f'\n== {name}: newly correct {x.gain.sum()} / newly wrong {x.loss.sum()}')
    g = x.groupby('label')[['gain', 'loss']].sum()
    g = g[(g.gain + g.loss) > 0]
    print(g.assign(net=g.gain - g.loss).sort_values('net', ascending=False).head(10))


gain_loss('baseline', 'exp2', '4. baseline -> experiment 2')
gain_loss('exp2', 'flow', '5. experiment 2 -> motion flow')

print('\n== 6. reverse test: stand/sit confusions (forward -> reverse)')
for k in M:
    a, b = d[k], r[k]
    print(f'{k:9s} stand as sit: {(a[a.label == "stand"].pred == "sit").sum()} -> '
          f'{(b[b.label == "stand"].pred == "sit").sum()} | sit as stand: '
          f'{(a[a.label == "sit"].pred == "stand").sum()} -> {(b[b.label == "sit"].pred == "stand").sum()}')
