"""Per-class top-1 accuracy: baseline vs order score (4-shot, seed 1024), and per-class change
(order score - baseline) for forward and reversed playback.
Usage: python analysis/class_acc_plot.py <results dir>
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = sys.argv[1]
B, O = '#2B7BE4', '#F28C38'
b = pd.read_csv(f'{R}/baseline_4shot_seed1024/predictions.csv')
e = pd.read_csv(f'{R}/exp2_4shot_seed1024/predictions.csv')
r = pd.read_csv(f'{R}/exp2_4shot_seed1024/predictions_reverse.csv')
acc = lambda d: 100 * d.groupby('label').correct.mean()
t = pd.DataFrame({'base': acc(b), 'ord': acc(e), 'rev': acc(r)})


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis='x', labelrotation=60, labelsize=8)
    for lab in ax.get_xticklabels():
        lab.set_ha('right')


# A. per-class accuracy, sorted by baseline
a = t.sort_values(['base', 'ord'], ascending=False)
x = np.arange(len(a)); w = 0.4
fig, ax = plt.subplots(figsize=(16, 4.8))
ax.bar(x - w / 2, a.base, w, color=B, label='Baseline')
ax.bar(x + w / 2, a.ord, w, color=O, label='Order score')
ax.axhline(100 * b.correct.mean(), ls='--', lw=0.8, color=B)
ax.axhline(100 * e.correct.mean(), ls='--', lw=0.8, color=O)
ax.text(len(a) - 0.5, 100 * b.correct.mean() - 4, f'baseline {100 * b.correct.mean():.1f}%',
        ha='right', fontsize=8, color=B)
ax.text(len(a) - 0.5, 100 * e.correct.mean() + 2, f'order score {100 * e.correct.mean():.1f}%',
        ha='right', fontsize=8, color=O)
ax.set_xticks(x, a.index); ax.set_xlim(-0.8, len(a) - 0.2)
ax.set_ylabel('Top-1 accuracy per class (%)'); ax.set_ylim(0, 105)
ax.legend(frameon=False, loc='upper right', bbox_to_anchor=(1, 1.08), ncol=2)
style(ax); plt.tight_layout()
plt.savefig(f'{R}/class_acc_compare.png', dpi=200); plt.close()

# B. per-class change, sorted by forward change
d = pd.DataFrame({'fwd': t.ord - t.base, 'rev': t.rev - t.base}).sort_values('fwd', ascending=False)
d = d[(d.fwd != 0) | (d.rev != 0)]
x = np.arange(len(d))
fig, ax = plt.subplots(figsize=(16, 4.6))
ax.bar(x - w / 2, d.fwd, w, color=B, label='Order score - baseline (forward)')
ax.bar(x + w / 2, d.rev, w, color=O, label='Order score - baseline (reversed)')
for i, v in enumerate(d.fwd):
    ax.text(i - w / 2, v + (0.8 if v >= 0 else -2.6), f'{v:+.0f}', ha='center', fontsize=6.5, color=B)
ax.axhline(0, color='black', lw=0.8)
ax.set_xticks(x, d.index); ax.set_xlim(-0.8, len(d) - 0.2)
ax.set_ylabel('Accuracy change (%p)')
ax.legend(frameon=False, loc='upper right')
style(ax); plt.tight_layout()
plt.savefig(f'{R}/class_acc_delta.png', dpi=200); plt.close()

t.round(1).sort_values('base', ascending=False).to_csv(f'{R}/class_acc.csv')
print('saved class_acc_compare.png, class_acc_delta.png, class_acc.csv')
