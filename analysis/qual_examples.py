"""Frame strips for chosen test videos with baseline / order-score / reversed predictions.
Usage: python analysis/qual_examples.py <results dir> <video root> <out.png>
"""
import os
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R, VROOT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
b = pd.read_csv(f'{R}/baseline_4shot_seed1024/predictions.csv')
e = pd.read_csv(f'{R}/exp2_4shot_seed1024/predictions.csv')
r = pd.read_csv(f'{R}/exp2_4shot_seed1024/predictions_reverse.csv')
NAMES = ['CharlieAndTheChocolateFactory_sit_f_nm_np1_le_med_7',
         'TheBoondockSaints_fall_floor_f_nm_np1_ba_bad_40',
         'Webbpitching0045-8-08_throw_f_cm_np1_ba_med_7',
         'Fellowship_2_run_f_cm_np2_fr_med_5',
         'The_Slow_Clap_clap_u_nm_np1_fr_bad_20']

paths = {}
for root, _, files in os.walk(VROOT):
    for f in files:
        paths[os.path.splitext(f)[0]] = os.path.join(root, f)


def row(df, name):
    return df[df.file.astype(str).str.contains(name, regex=False)].iloc[0]


def frames(path, k=4):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in np.linspace(0.1 * n, 0.9 * n - 1, k).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, img = cap.read()
        out.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if ok else np.zeros((240, 320, 3), np.uint8))
    return out


fig, axes = plt.subplots(len(NAMES), 4, figsize=(12, 2.35 * len(NAMES)), gridspec_kw=dict(wspace=0.03, hspace=0.32))
for i, name in enumerate(NAMES):
    rb, re_, rr = row(b, name), row(e, name), row(r, name)
    for j, img in enumerate(frames(paths[name])):
        axes[i, j].imshow(img)
        axes[i, j].axis('off')
    axes[i, 0].set_title(
        f'GT: {re_.label}   |   Baseline: {rb.pred} ({rb.conf:.2f})   |   '
        f'Order score: {re_.pred} ({re_.conf:.2f})   |   Reversed: {rr.pred}',
        loc='left', fontsize=10)
plt.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.01)
plt.savefig(OUT, dpi=150)
print('saved', OUT)
