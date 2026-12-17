"""Sanity check for MOTION_FLOW before training: run a trained checkpoint over the 4-shot TRAINING
videos (not the test set), compute the five motion amounts and rho under a few filter settings,
and draw motion maps for a few classes. Used once to choose the fixed filter strengths.

Usage (1 GPU):
  MOTION_FLOW=1 python tools/motion_flow_check.py \
    -cfg configs/few_shot/finetuning_few_shot/hmdb51/16_32_vifi_clip_4_shot.yaml \
    --resume /path/ckpt_epoch_49.pth --out /path/motion_check \
    --opts DATA.ROOT /content/videos/
Outputs in --out: features.csv, summary.txt, maps_<class>.png
"""
import argparse
import logging
import os
import os.path as osp
import sys

os.environ['MOTION_FLOW'] = '1'  # make the encoder keep patch tokens and attention
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from utils.config import get_config  # noqa: E402
from trainers import vificlip, motion_flow as mf  # noqa: E402
from datasets.build import img_norm_cfg  # noqa: E402
from tools.dump_features import build_loader  # noqa: E402

LAYERS = [5, 8, 11]          # encoder blocks whose patch tokens are compared (0-based, 11 = last)
SETTINGS = {  # (time, space, attention, artifact-norm) filter strengths
    'off': (0.0, 0.0, 0.0, 0.0),
    'off_mask': (0.0, 0.0, 0.0, 2.0),
    'mid_mask': (0.5, 0.5, 0.0, 2.0),
}
SHOW = ['stand', 'sit', 'jump', 'throw', 'clap', 'wave', 'run', 'walk']


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--config', '-cfg', required=True)
    p.add_argument('--resume', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--list', default=None, help='annotation file (default: TRAIN_FILE of the config)')
    p.add_argument('--opts', nargs='+', default=None)
    a = p.parse_args()
    a.batch_size = a.accumulation_steps = a.pretrained = None
    a.output = '/tmp/motion_flow_check'
    a.only_test = True
    a.local_rank = 0
    return a


def attention_centre_stats(att):
    """att [B, T, N] -> mean distance of the attention centroid from the image centre (patches),
    and the share of attention inside the central 4 x 4 patches (uniform would be 16/196 = 8%)."""
    g = mf.GRID
    a = att.float().mean(1)
    a = a / a.sum(-1, keepdim=True)
    yy, xx = torch.meshgrid(torch.arange(g, device=a.device).float(), torch.arange(g, device=a.device).float(),
                            indexing='ij')
    yy, xx = yy.reshape(-1), xx.reshape(-1)
    cy, cx = (a * yy).sum(-1), (a * xx).sum(-1)
    dist = ((cy - (g - 1) / 2) ** 2 + (cx - (g - 1) / 2) ** 2).sqrt()
    central = ((yy >= 5) & (yy <= 8) & (xx >= 5) & (xx <= 8)).float()
    return dist, (a * central).sum(-1)


def draw(path, title, imgs, maps, att, nrm):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    mean = np.array(img_norm_cfg['mean']).reshape(3, 1, 1)
    std = np.array(img_norm_cfg['std']).reshape(3, 1, 1)
    T = imgs.shape[0]
    pick = [0, T // 3, 2 * T // 3, T - 1]
    fig, ax = plt.subplots(2, 5, figsize=(16, 6.5))
    for k, t in enumerate(pick):
        im = (imgs[t].float().cpu().numpy() * std + mean).transpose(1, 2, 0)   # RGB, 0..255
        ax[0, k].imshow(np.clip(im, 0, 255).astype(np.uint8))
        ax[0, k].set_title(f'frame {t}')
    m0 = maps['m0'][0].sum(0).view(mf.GRID, mf.GRID).cpu()
    m3 = maps['m3'][0].sum(0).view(mf.GRID, mf.GRID).cpu()
    ax[0, 4].imshow(att[0].float().mean(0).view(mf.GRID, mf.GRID).cpu(), cmap='magma')
    ax[0, 4].set_title('CLS attention (mean)')
    ax[1, 0].imshow(m0, cmap='viridis'); ax[1, 0].set_title('raw motion (sum over time)')
    ax[1, 1].imshow(m3, cmap='viridis'); ax[1, 1].set_title('refined motion')
    rows = maps['m3'][0].view(-1, mf.GRID, mf.GRID).sum(-1).T.cpu()       # [rows, time]
    ax[1, 2].imshow(rows, aspect='auto', cmap='viridis'); ax[1, 2].set_title('rows (top=0) x time')
    ax[1, 2].set_xlabel('moment'); ax[1, 2].set_ylabel('row')
    cols = maps['m3'][0].view(-1, mf.GRID, mf.GRID).sum(-2).T.cpu()
    ax[1, 3].imshow(cols, aspect='auto', cmap='viridis'); ax[1, 3].set_title('cols x time')
    ax[1, 4].imshow(nrm.float().mean(0).view(mf.GRID, mf.GRID).cpu(), cmap='magma')
    ax[1, 4].set_title('token norm (artifacts bright)')
    for a in ax.flat:
        if a is not ax[1, 2] and a is not ax[1, 3]:
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


@torch.no_grad()
def main():
    args = parse()
    cfg = get_config(args)
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger('motion_check')
    os.makedirs(args.out, exist_ok=True)

    import pandas as pd
    class_names = pd.read_csv(cfg.DATA.LABEL_LIST)['name'].tolist()
    model = vificlip.returnCLIP(cfg, logger=logger, class_names=class_names).cuda().eval()
    ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
    sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in ckpt['model'].items()}
    for k in ['prompt_learner.token_prefix', 'prompt_learner.token_suffix', 'prompt_learner.complete_text_embeddings']:
        sd.pop(k, None)
    logger.info(f'loaded {args.resume}: {model.load_state_dict(sd, strict=False)}')

    ann = args.list or cfg.DATA.TRAIN_FILE
    model.image_encoder.transformer.keep_layers = list(LAYERS)
    ds, loader = build_loader(cfg, ann)
    files = [osp.basename(v['filename']) for v in ds.video_infos]
    rows, drawn, att_d, att_c, masked = [], set(), [], [], {L: [] for L in LAYERS}
    idx = 0
    for i, batch in enumerate(loader):
        imgs = batch['imgs'].cuda(non_blocking=True)
        b, t, c, h, w = imgs.shape
        labels = batch['label'].reshape(-1).tolist()
        with torch.autocast('cuda', enabled=cfg.TRAIN.OPT_LEVEL != 'O0'):
            model.image_encoder(imgs.reshape(-1, c, h, w).type(model.dtype))
        per = {}
        for L in LAYERS:
            tok, att = model.flow_inputs(b, t, layer=L)
            if L == LAYERS[0]:
                d, cshare = attention_centre_stats(att)
                att_d += d.tolist(); att_c += cshare.tolist()
            nrm = tok.float().norm(dim=-1)
            masked[L] += (nrm > 2.0 * nrm.median(dim=-1, keepdim=True).values).float().mean((1, 2)).tolist()
            for name, (st, ss, sa, nk) in SETTINGS.items():
                f, r, maps = mf.features(tok, att, return_maps=True, s_time=st, s_space=ss, s_attn=sa,
                                         attn_clip=0.99, norm_k=nk)
                per[(L, name)] = (f.cpu(), r.cpu(), maps)
            for j in range(b):
                cname = class_names[labels[j]]
                if cname in ('stand', 'sit', 'jump', 'throw') and (cname, L) not in drawn:
                    maps = {k: v[j:j + 1] for k, v in per[(L, 'mid_mask')][2].items()}
                    draw(osp.join(args.out, f'maps_{cname}_L{L}.png'), f'{cname} (block {L}): {files[idx + j]}',
                         imgs[j], maps, att[j:j + 1], nrm[j])
                    drawn.add((cname, L))
        for j in range(b):
            row = dict(file=files[idx], label=class_names[labels[j]])
            for (L, name), (f, r, _) in per.items():
                for k, fn in enumerate(mf.FEATURE_NAMES):
                    row[f'L{L}_{name}_{fn}'] = float(f[j, k])
                row[f'L{L}_{name}_rho'] = float(r[j])
            rows.append(row)
            idx += 1
        if i % 20 == 0:
            logger.info(f'{i}/{len(loader)}')

    df = pd.DataFrame(rows)
    df.to_csv(osp.join(args.out, 'features.csv'), index=False)
    lines = [f'videos: {len(df)} from {ann}',
             f'attention share in the central 4x4 patches: mean {100 * np.mean(att_c):.1f}% (uniform = 8.2%)',
             'artifact-like tokens (norm > 2 x median): ' +
             ', '.join(f'block {L}: {100 * np.mean(masked[L]):.1f}%' for L in LAYERS), '',
             'config            rho   stand(up-down)  sit(up-down)  stand-sit   (values scaled like training)']
    tables = {}
    for L in LAYERS:
        for name in SETTINGS:
            cols = [f'L{L}_{name}_{k}' for k in mf.FEATURE_NAMES]
            sub = df.groupby('label')[cols].mean() / df[cols].abs().mean().values
            sub.columns = mf.FEATURE_NAMES
            sub['up-down'] = sub['up'] - sub['down']
            tables[(L, name)] = sub
            st, si = sub.loc['stand', 'up-down'], sub.loc['sit', 'up-down']
            lines.append(f'block {L:2d} {name:9s} {df[f"L{L}_{name}_rho"].mean():.3f}   {st:+.2f}           '
                         f'{si:+.2f}         {st - si:+.2f}')
    lines.append('')
    lines.append('expected if the idea works: stand(up-down) > 0, sit(up-down) < 0, stand-sit clearly > 0')
    lines.append('note: only 4 training videos per class, so class means are noisy')
    for key in [(L, 'mid_mask') for L in LAYERS]:
        lines.append(f'\n[block {key[0]} mid_mask] per class')
        lines.append(tables[key].loc[[c for c in SHOW if c in tables[key].index]].round(2).to_string())
    txt = '\n'.join(lines)
    open(osp.join(args.out, 'summary.txt'), 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
