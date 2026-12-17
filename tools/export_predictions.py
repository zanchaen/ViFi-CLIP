"""Per-video predictions and metrics of a trained checkpoint on the test list (for the zip, for
per-class comparison between models, and for the reverse-playback test).

The model is built from the same environment flags used in training, e.g.
  baseline:       (no flags)
  experiment 2:   MOTION_HEAD=1
  motion flow:    MOTION_HEAD=1 MOTION_FLOW=1 MF_TOKEN_LAYER=11 MF_NORM_K=2 MF_S_TIME=0 MF_S_SPACE=0 MF_AXES=vhr

Usage (1 GPU):
  MOTION_HEAD=1 python tools/export_predictions.py \
    -cfg configs/few_shot/finetuning_few_shot/hmdb51/16_32_vifi_clip_4_shot.yaml \
    --resume /path/ckpt_epoch_49.pth --out /path/predictions.csv [--reverse] \
    --opts DATA.ROOT /content/videos/
Writes predictions.csv (file, label, pred, conf, top5, correct) and predictions_metrics.json.
"""
import argparse
import json
import logging
import os
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from utils.config import get_config  # noqa: E402
from trainers import vificlip  # noqa: E402
from tools.dump_features import build_loader  # noqa: E402

FLAG_NAMES = ['MOTION_HEAD', 'MOTION_POOL', 'MOTION_TEXT', 'MOTION_SEGS', 'MOTION_SPEED', 'TDIFF_ALPHA',
              'MOTION_FLOW', 'MF_TOKEN_LAYER', 'MF_NORM_K', 'MF_S_TIME', 'MF_S_SPACE', 'MF_S_ATTN', 'MF_AXES']


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--config', '-cfg', required=True)
    p.add_argument('--resume', required=True)
    p.add_argument('--out', required=True, help='output csv path')
    p.add_argument('--list', default=None, help='annotation file (default: VAL_FILE = test list)')
    p.add_argument('--reverse', action='store_true', help='feed the frames in reverse order')
    p.add_argument('--opts', nargs='+', default=None)
    a = p.parse_args()
    a.batch_size = a.accumulation_steps = a.pretrained = None
    a.output = '/tmp/export_predictions'
    a.only_test = True
    a.local_rank = 0
    return a


@torch.no_grad()
def main():
    args = parse()
    cfg = get_config(args)
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger('export')
    import pandas as pd
    class_names = pd.read_csv(cfg.DATA.LABEL_LIST)['name'].tolist()

    model = vificlip.returnCLIP(cfg, logger=logger, class_names=class_names).cuda().eval()
    ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
    sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in ckpt['model'].items()}
    for k in ['prompt_learner.token_prefix', 'prompt_learner.token_suffix', 'prompt_learner.complete_text_embeddings']:
        sd.pop(k, None)
    msg = model.load_state_dict(sd, strict=False)
    logger.info(f'loaded {args.resume}: {msg}')
    bad = [k for k in msg.missing_keys + msg.unexpected_keys if 'motion' in k or k.startswith('mf_')]
    if bad:
        raise RuntimeError(f'motion weights do not match ({bad}): use the same env flags as in training')

    ann = args.list or cfg.DATA.VAL_FILE
    ds, loader = build_loader(cfg, ann)
    files = [osp.basename(v['filename']) for v in ds.video_infos]
    rows, idx = [], 0
    for i, batch in enumerate(loader):
        imgs = batch['imgs'].cuda(non_blocking=True)
        if args.reverse:
            imgs = imgs.flip(1)                                    # [B, T, C, H, W]: reverse time
        labels = batch['label'].reshape(-1).tolist()
        with torch.autocast('cuda', enabled=cfg.TRAIN.OPT_LEVEL != 'O0'):
            logits = model(imgs)
        prob = logits.float().softmax(-1)
        conf, top5 = prob.topk(5, dim=-1)
        for j in range(imgs.shape[0]):
            rows.append(dict(file=files[idx], label=class_names[labels[j]], pred=class_names[top5[j, 0].item()],
                             conf=round(conf[j, 0].item(), 4),
                             top5='|'.join(class_names[c] for c in top5[j].tolist()),
                             correct=int(top5[j, 0].item() == labels[j])))
            idx += 1
        if i % 100 == 0:
            logger.info(f'{i}/{len(loader)}')

    df = pd.DataFrame(rows)
    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)
    top5_hit = np.mean([r['label'] in r['top5'].split('|') for r in rows])
    metrics = dict(checkpoint=args.resume, list=ann, reverse=args.reverse, n=len(df),
                   top1=round(100 * df.correct.mean(), 3), top5=round(100 * top5_hit, 3),
                   flags={k: os.environ[k] for k in FLAG_NAMES if k in os.environ},
                   per_class=(100 * df.groupby('label').correct.mean()).round(2).to_dict())
    json.dump(metrics, open(osp.splitext(args.out)[0] + '_metrics.json', 'w'), indent=1, ensure_ascii=False)
    logger.info(f'top-1 {metrics["top1"]:.2f}  top-5 {metrics["top5"]:.2f}  ({len(df)} videos, reverse={args.reverse})')


if __name__ == '__main__':
    main()
