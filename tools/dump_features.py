"""Dump per-video features and predictions for offline analysis.

Saves, for every video in the given list(s), the per-frame visual features
(before temporal mean), the class text features, logit scale, labels, file
names and video lengths. With these, the model's logits can be rebuilt
exactly on CPU:  logits = scale * norm(mean_t(frame_feats)) @ text_feats.T

Usage (1 GPU, no torchrun needed):
  python tools/dump_features.py \
    -cfg configs/few_shot/finetuning_few_shot/hmdb51/16_32_vifi_clip_4_shot.yaml \
    --resume /path/ckpt_epoch_49.pth --out /path/feats_4shot.npz \
    --opts DATA.ROOT /content/videos/

Vanilla CLIP (no fine-tuning): drop --resume and add TRAINER.ViFi_CLIP.ZS_EVAL True to --opts.
학습한 체크포인트로 테스트 영상 1,530개와 학습 영상 204개를 한 번 통과시키고, {프레임별 특징, 클래스 텍스트 특징, 정답, 파일 이름, 영상 길이}을 파일 하나로 저장
"""
import argparse
import logging
import os
import os.path as osp
import sys
from functools import partial

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from utils.config import get_config  # noqa: E402
from trainers import vificlip  # noqa: E402
from datasets.build import VideoDataset, mmcv_collate, img_norm_cfg  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--config', '-cfg', required=True)
    p.add_argument('--resume', default=None)
    p.add_argument('--out', required=True)
    p.add_argument('--lists', nargs='+', default=None,
                   help='annotation files to dump (default: VAL_FILE and TRAIN_FILE of the config)')
    p.add_argument('--opts', nargs='+', default=None)
    a = p.parse_args()
    # fields expected by get_config
    a.batch_size = a.accumulation_steps = a.pretrained = None
    a.output = '/tmp/dump_features'
    a.only_test = True
    a.local_rank = 0
    return a


def build_loader(cfg, ann_file):
    scale_resize = int(256 / 224 * cfg.DATA.INPUT_SIZE)
    pipeline = [  # identical to the validation pipeline in datasets/build.py
        dict(type='DecordInit'),
        dict(type='SampleFrames', clip_len=1, frame_interval=1, num_clips=cfg.DATA.NUM_FRAMES, test_mode=True),
        dict(type='DecordDecode'),
        dict(type='Resize', scale=(-1, scale_resize)),
        dict(type='CenterCrop', crop_size=cfg.DATA.INPUT_SIZE),
        dict(type='Normalize', **img_norm_cfg),
        dict(type='FormatShape', input_format='NCHW'),
        dict(type='Collect', keys=['imgs', 'label'], meta_keys=[]),
        dict(type='ToTensor', keys=['imgs']),
    ]
    ds = VideoDataset(ann_file=ann_file, data_prefix=cfg.DATA.ROOT,
                      labels_file=cfg.DATA.LABEL_LIST, pipeline=pipeline)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=2, shuffle=False, drop_last=False,
        num_workers=int(os.environ.get('NUM_WORKERS', 2)), pin_memory=True,
        collate_fn=partial(mmcv_collate, samples_per_gpu=2))
    return ds, loader


def num_frames(path):
    import decord
    try:
        return len(decord.VideoReader(path))
    except Exception:
        return -1


@torch.no_grad()
def main():
    args = parse()
    cfg = get_config(args)
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger('dump')

    lists = args.lists or [cfg.DATA.VAL_FILE, cfg.DATA.TRAIN_FILE]
    import pandas as pd
    class_names = pd.read_csv(cfg.DATA.LABEL_LIST)['name'].tolist()

    model = vificlip.returnCLIP(cfg, logger=logger, class_names=class_names).cuda().eval()
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
        sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in ckpt['model'].items()}
        for k in ['prompt_learner.token_prefix', 'prompt_learner.token_suffix',
                  'prompt_learner.complete_text_embeddings']:
            sd.pop(k, None)
        msg = model.load_state_dict(sd, strict=False)
        logger.info(f'loaded {args.resume}: {msg}')
    else:
        logger.info('no checkpoint: dumping vanilla CLIP features')

    with torch.autocast('cuda', enabled=cfg.TRAIN.OPT_LEVEL != 'O0'):
        text = model.text_encoder(model.prompt_learner(), model.tokenized_prompts)
    text = (text / text.norm(dim=-1, keepdim=True)).float().cpu().numpy()
    scale = float(model.logit_scale.exp().item())

    out = dict(text_feats=text, logit_scale=np.float32(scale), class_names=np.array(class_names))
    for ann in lists:
        tag = osp.splitext(osp.basename(ann))[0]
        ds, loader = build_loader(cfg, ann)
        feats, labels = [], []
        for i, batch in enumerate(loader):
            imgs = batch['imgs'].cuda(non_blocking=True)
            b, tn, c, h, w = imgs.shape
            imgs = imgs.view(b, tn, c, h, w)
            with torch.autocast('cuda', enabled=cfg.TRAIN.OPT_LEVEL != 'O0'):
                f = model.image_encoder(imgs.reshape(-1, c, h, w).type(model.dtype))
            feats.append(f.view(b, tn, -1).half().cpu())
            labels.append(batch['label'].reshape(-1).cpu())
            if i % 100 == 0:
                logger.info(f'{tag}: {i}/{len(loader)}')
        frame_feats = torch.cat(feats).numpy()          # [N, T, 512] fp16
        labels = torch.cat(labels).numpy().astype(np.int64)
        files = [vi['filename'] for vi in ds.video_infos]
        lengths = np.array([num_frames(p) for p in files], dtype=np.int64)

        v = frame_feats.astype(np.float32).mean(1)
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        pred = (v @ text.T).argmax(1)
        logger.info(f'{tag}: N={len(labels)}  top-1 = {100 * (pred == labels).mean():.2f}%')

        out[f'{tag}_frame_feats'] = frame_feats
        out[f'{tag}_labels'] = labels
        out[f'{tag}_files'] = np.array([osp.basename(p) for p in files])
        out[f'{tag}_num_frames'] = lengths

    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    logger.info(f'saved {args.out}')


if __name__ == '__main__':
    main()
