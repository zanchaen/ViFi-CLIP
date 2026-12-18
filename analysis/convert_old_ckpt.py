"""Convert a MOTION_HEAD checkpoint saved by the 29 Nov code (motion_proto of shape [C, D]) to the
current shape [1, C, D]. The computation is the same (2 segments = late - early); only the
parameter shape changed when segment / ARP options were added.

Usage: python analysis/convert_old_ckpt.py <old ckpt_epoch_49.pth> <new path>
"""
import sys

import torch

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location='cpu', weights_only=False)
sd = ck['model']
for k in list(sd):
    if k.endswith('motion_proto') and sd[k].dim() == 2:
        sd[k] = sd[k].unsqueeze(0)
        print('fixed', k, tuple(sd[k].shape))
torch.save({'model': sd}, dst)
print('saved', dst)
