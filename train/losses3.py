"""三分量增益版的训练损失：动作网格上取 IoU 最优的 (g_c, g_s, g_θ)，做软/硬 BCE。

与 losses.policy_target 的区别：动作空间包含**恒等 (0,0,0)**，所以"不改"是一等公民；
边界损失沿用 losses.boundary_loss（与推理同一套 GT 支撑线标签）。
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from eps_refiner_v9.refiner import profiles, project
from eps_refiner_v9.evidence8 import features
from eps_refiner_v9.policy9 import inputs9, statistics
from train.gains3 import apply_gains3
from train.losses import boundary_loss, _pair_iou

GRID = (0.0, 0.5, 1.0, 1.5)          # 每个分量的候选增益（0=恒等，1=纯几何读出）


def action_grid(device, dtype):
    g = torch.tensor(GRID, device=device, dtype=dtype)
    a, b_, c = torch.meshgrid(g, g, g, indexing='ij')
    return torch.stack([a.reshape(-1), b_.reshape(-1), c.reshape(-1)], 1)   # (64,3)


def policy_target3(b, r, t, valid, soft=True, temp=0.05):
    """返回 (目标 σ (N,3) ∈[0,1], 掩码, 最优动作 IoU)。blend=1 时 σ = g/2。"""
    N = len(b)
    if N == 0:
        return torch.zeros((0, 3), device=b.device), valid, torch.zeros(0, device=b.device)
    grid = action_grid(b.device, b.dtype)
    G = grid.shape[0]
    with torch.no_grad():
        rd = r.detach()
        out = apply_gains3(b.repeat(G, 1), rd.repeat(G, 1), grid.repeat_interleave(N, 0))
        iou = _pair_iou(out, t.repeat(G, 1)).reshape(G, N)
        iou = torch.where(valid[None, :].expand(G, N), iou, torch.full_like(iou, -1.0))
        if soft:
            w = torch.softmax(iou / temp, 0)                      # (G,N) 各动作权重
            g_soft = (w[:, :, None] * grid[:, None, :]).sum(0)    # (N,3) 期望增益
            tgt = (g_soft / 2.0).clamp(0, 1)                      # σ = g/2
        else:
            _, idx = iou.max(0)
            tgt = (grid[idx.long()] / 2.0).clamp(0, 1)
        best_iou, _ = iou.max(0)
    return tgt, valid & (best_iou > 0), best_iou


def step_loss3(model, item, w_boundary=1.0, w_policy=0.5, chunk=48, soft=True):
    rgb = item['rgb'].to(next(model.parameters()).device)
    b = item['b'].to(rgb.device)
    t = item['t'].to(rgb.device)
    valid = item['valid'].to(rgb.device)
    frame = item['frame']
    lb = lp = 0.0
    n = nhit = 0
    for sl in torch.split(torch.arange(len(b), device=b.device), chunk):
        bb, tt, vv = b[sl], t[sl], valid[sl]
        p = profiles(rgb, bb)
        logits = model.image_head.logits(p, bb)
        r = project(logits, bb)
        x = inputs9(features(bb, r, logits), statistics(logits), model.kind)
        g, s = model.policy(x)
        l1, h = boundary_loss(logits, p, bb, tt, vv, frame)
        tgt, m, _ = policy_target3(bb, r, tt, vv, soft=soft)
        l2 = F.binary_cross_entropy(s[m], tgt[m]) if m.sum() > 0 else s.sum() * 0.0
        w = len(sl) / max(len(b), 1)
        lb = lb + l1 * w
        lp = lp + l2 * w
        n += len(sl)
        nhit += h
    return w_boundary * lb + w_policy * lp, dict(n_boxes=n, n_hit=nhit,
                                                 boundary=float(lb), policy=float(lp))
