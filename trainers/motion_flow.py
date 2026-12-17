"""Sliced motion transport on CLIP patch tokens (MOTION_FLOW=1).

Three parts, matching the report:
  (1) motion_map()       where something moved: patch-token change, refined by fixed filters
  (2) axis_transport()   which way it moved: 1D optimal transport between neighbouring moments
                         along three flip-safe axes (vertical, horizontal, radial)
  (3) features()         the five amounts U, D, S, O, I and the reliability rho
The gated residual that adds them to the logits lives in trainers/vificlip.py.

Nothing here is learned and nothing here sends gradients back into the encoder.
"""
import os

import torch

GRID = 14          # ViT-B/16 at 224px: 14 x 14 patches
RAD_BINS = 10      # radial distance bins (in patch units)
FEATURE_NAMES = ['up', 'down', 'side', 'out', 'in']
AXIS_FEATURES = {'v': [0, 1], 'h': [2], 'r': [3, 4]}   # vertical, horizontal, radial


def axis_index():
    """MF_AXES picks the axes used for the score, e.g. 'v' (up, down only) or 'vhr' (all five)."""
    axes = os.environ.get('MF_AXES', 'vhr')
    return [i for a in 'vhr' if a in axes for i in AXIS_FEATURES[a]]


def filter_strengths():
    """Fixed filter strengths in [0, 1] (0 = filter off). Chosen once on training videos, then fixed."""
    return dict(s_time=float(os.environ.get('MF_S_TIME', '0.5')),
                s_space=float(os.environ.get('MF_S_SPACE', '0.5')),
                s_attn=float(os.environ.get('MF_S_ATTN', '0')),
                attn_clip=float(os.environ.get('MF_ATTN_CLIP', '0.99')),
                norm_k=float(os.environ.get('MF_NORM_K', '2.0')))


# ----------------------------------------------------------------------------- (1) motion map
def motion_map(tokens, attn=None, s_time=0.5, s_space=0.5, s_attn=0.0, attn_clip=0.99, norm_k=2.0):
    """tokens: [B, T, N, D] patch tokens of T frames (N = GRID * GRID).
    attn:   [B, T, N] CLS -> patch attention of each frame, or None.
    norm_k: patches whose token norm exceeds norm_k x the frame median are treated as ViT
            artifact tokens and ignored (0 = keep all).
    Returns raw map m0 [B, T-1, N], refined map m3 [B, T-1, N] and persistence map [B, N]."""
    z = tokens.float()
    nrm = z.norm(dim=-1)                                                     # [B, T, N]
    z = z / (nrm[..., None] + 1e-6)
    m0 = (1.0 - (z[:, 1:] * z[:, :-1]).sum(-1)).clamp(min=0)               # change of each patch
    if norm_k > 0:
        art = nrm > norm_k * nrm.median(dim=-1, keepdim=True).values         # artifact tokens
        m0 = m0 * (~(art[:, 1:] | art[:, :-1])).float()

    # 1. camera: what changed everywhere at once is removed
    m1 = torch.relu(m0 - m0.median(dim=-1, keepdim=True).values)

    # 2. time: keep motion that continues into the previous OR the next moment (soft)
    pad = torch.zeros_like(m1[:, :1])
    nb = torch.maximum(torch.cat([pad, m1[:, :-1]], 1), torch.cat([m1[:, 1:], pad], 1))
    g = nb / (nb.amax(-1, keepdim=True) + 1e-6)
    m2 = m1 * (1.0 - s_time + s_time * g)

    # 3. space: regions that kept moving, times where CLIP looks (soft)
    persist = m2.sum(1)                                                      # [B, N]
    w = 1.0 - s_space + s_space * (persist / (persist.amax(-1, keepdim=True) + 1e-6))[:, None]
    if attn is not None and s_attn > 0:
        a = attn.float()
        a = 0.5 * (a[:, 1:] + a[:, :-1])                                     # moment t = frames t, t+1
        hi = torch.quantile(a, attn_clip, dim=-1, keepdim=True)               # cut artifact tokens
        a = torch.minimum(a, hi) / (hi + 1e-6)
        w = w * (1.0 - s_attn + s_attn * a)
    m3 = m2 * w
    return m0, m3, persist


# ----------------------------------------------------------------------------- (2) transport
def transport_1d(p, q):
    """Optimal plan between 1D distributions p, q [..., n] for cost |i - j|: match the mass in
    order (north-west corner on the cumulative sums). Returns plan [..., n, n], plan[i, j] = mass i -> j."""
    P, Q = p.cumsum(-1), q.cumsum(-1)
    lo = torch.maximum((P - p)[..., :, None], (Q - q)[..., None, :])
    hi = torch.minimum(P[..., :, None], Q[..., None, :])
    return (hi - lo).clamp(min=0)


def _shift(n, device):
    i = torch.arange(n, device=device, dtype=torch.float32)
    return i[None, :] - i[:, None]                                            # j - i


def axis_transport(profiles):
    """profiles: [B, M, n] mass along one axis at M moments. Returns, per neighbouring pair,
    (mass moved to smaller index, mass moved to larger index) weighted by distance: two [B, M-1]."""
    p = profiles / (profiles.sum(-1, keepdim=True) + 1e-6)
    plan = transport_1d(p[:, :-1], p[:, 1:])                                  # [B, M-1, n, n]
    d = _shift(profiles.shape[-1], profiles.device)
    to_small = (plan * torch.relu(-d)).sum((-1, -2))
    to_large = (plan * torch.relu(d)).sum((-1, -2))
    return to_small, to_large


# ----------------------------------------------------------------------------- (3) features
def features(tokens, attn=None, return_maps=False, **strengths):
    """Returns feats [B, 5] = (up, down, side, out, in) and reliability rho [B]."""
    strengths = strengths or filter_strengths()
    m0, m3, persist = motion_map(tokens, attn, **strengths)
    B, M, N = m3.shape
    grid = m3.view(B, M, GRID, GRID)

    rows = grid.sum(-1)                                                       # [B, M, 14] (row 0 = top)
    cols = grid.sum(-2)                                                       # [B, M, 14]
    yy, xx = torch.meshgrid(torch.arange(GRID, device=m3.device, dtype=torch.float32),
                            torch.arange(GRID, device=m3.device, dtype=torch.float32), indexing='ij')
    yy, xx = yy.reshape(-1), xx.reshape(-1)
    wsum = persist.sum(-1, keepdim=True) + 1e-6
    cy, cx = (persist * yy).sum(-1, keepdim=True) / wsum, (persist * xx).sum(-1, keepdim=True) / wsum
    dist = ((yy - cy) ** 2 + (xx - cx) ** 2).sqrt()                          # [B, N] from motion centre
    bins = dist.floor().long().clamp(max=RAD_BINS - 1)
    rad = torch.zeros(B, M, RAD_BINS, device=m3.device).scatter_add_(
        -1, bins[:, None, :].expand(B, M, N), m3)

    up, down = axis_transport(rows)                                           # smaller row = up
    left, right = axis_transport(cols)
    inward, outward = axis_transport(rad)

    energy = m3.mean(-1)                                                      # [B, M]
    e = torch.minimum(energy[:, :-1], energy[:, 1:])                          # both moments must move
    feats = torch.stack([(e * x).mean(1) for x in (up, down, left + right, outward, inward)], -1)
    rho = m3.sum((1, 2)) / (m0.sum((1, 2)) + 1e-6)
    if return_maps:
        return feats, rho, dict(m0=m0, m3=m3, persist=persist, centre=torch.cat([cy, cx], -1))
    return feats, rho
