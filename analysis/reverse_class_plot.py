"""Per-class accuracy of baseline, order score (forward) and order score (reversed) for the
motion classes discussed in the report. Numbers are computed from predictions[_reverse].csv.
Usage: python analysis/reverse_class_plot.py <results dir>
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = sys.argv[1]
GAIN = ['sit', 'clap', 'fall floor', 'jump', 'run', 'throw']
OTHER = ['walk', 'wave', 'dive']
B, O, OL = '#2B7BE4', '#F28C38', '#FBD3B0'

acc = lambda f: 100 * pd.read_csv(f).groupby('label').correct.mean()
base = acc(f'{R}/baseline_4shot_seed1024/predictions.csv')
fwd = acc(f'{R}/exp2_4shot_seed1024/predictions.csv')
rev = acc(f'{R}/exp2_4shot_seed1024/predictions_reverse.csv')
cls = GAIN + OTHER
t = pd.DataFrame({'baseline': base[cls], 'order_fwd': fwd[cls], 'order_rev': rev[cls]})
t.round(1).to_csv(f'{R}/reverse_classes.csv')
print(t.round(1))

x = np.arange(len(cls)); w = 0.27
fig, ax = plt.subplots(figsize=(11, 4.3), dpi=200)
bars = [ax.bar(x - w, t.baseline, w, color=B, label='Baseline'),
        ax.bar(x, t.order_fwd, w, color=O, label='Order score (forward)'),
        ax.bar(x + w, t.order_rev, w, color=OL, edgecolor=O, hatch='///', lw=0.8,
               label='Order score (reversed)')]
for bs, vals in zip(bars, (t.baseline, t.order_fwd, t.order_rev)):
    for b_, v in zip(bs, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 1.0, f'{v:.0f}', ha='center', fontsize=7.5,
                color='#333333')
ax.axvline(len(GAIN) - 0.5, color='#999999', lw=0.8, ls=':')
ax.text((len(GAIN) - 1) / 2, 70, 'Gained with order score, lost when reversed', ha='center',
        fontsize=9, color='#333333')
ax.text(len(GAIN) + (len(OTHER) - 1) / 2, 70, 'Other', ha='center', fontsize=9, color='#333333')
ax.set_xticks(x, cls, fontsize=10)
ax.set_ylabel('Top-1 accuracy (%)'); ax.set_ylim(0, 75)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.13), fontsize=9)
plt.tight_layout()
plt.savefig(f'{R}/reverse_classes.png', facecolor='white')
print('saved reverse_classes.png, reverse_classes.csv')
