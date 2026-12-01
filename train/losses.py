"""精修器训练损失（与推理路径逐算子对齐）。

两路监督，对应模块自己的两个头：
  1) 边界网络：4 边 × 7 条探针 × (17 个位置 bin + 1 个 miss) 的 CE；
     标签由 GT 支撑线解出（复用 refiner.labels()），无目标的框全部监督为 miss。
  2) 控制头：**IoU 效用拟合** —— 在 [1-b, 1+b] 的增益网格上找让 IoU 最大的 g*，
     把 (g*-1)/blend 映到 sigmoid 目标 p*，对两个增益做 BCE（软标签）。
     这与模块的 apply_gains 参数化完全一致，控制头零初始化时等价于纯几何读出。
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from eps_refiner_v9.refiner import BINS, MAX_ANGLE, TRACES  # noqa: F401
from eps_refiner_v9.refiner import labels as gt_labels, layout, profiles, project
from eps_refiner_v9.evidence8 import apply_gains, features
from eps_refiner_v9.policy9 import inputs9, statistics


def boundary_loss(logits, p, b, t, valid, frame):
    """logits: (N,4,7,18)；p: profiles 输出 (N,4,7,17,4)；返回 (loss, 命中框数)。"""
    N = logits.shape[0]
    if N == 0:
        return logits.sum() * 0.0, 0
    W, H = frame
    with torch.no_grad():
        d, hit, _, angle = gt_labels(b, t, valid, (H, W))
        pos = valid[:, None, None] & hit & (d.abs() <= 1.0) & (angle.abs() <= MAX_ANGLE)[:, None, None]
        bin_idx = ((d + 1) * ((BINS - 1) / 2.0)).round().clamp(0, BINS - 1)
        lab = torch.where(pos, bin_idx, torch.full_like(bin_idx, BINS))
        vm = p[..., 3].mean(-1) > 0.5                     # (N,4,7) 探针基本在图内
        mask = vm
        if mask.sum() == 0:
            return logits.sum() * 0.0, 0
    logp = F.log_softmax(logits, -1)
    ce = -logp.gather(-1, lab[..., None].long()).squeeze(-1)     # (N,4,7)
    loss = (ce * mask).sum() / mask.sum().clamp_min(1)
    return loss, int(pos.sum())


def policy_sigmoid(policy, x):
    """复刻 Gains.forward 的内部：返回 sigmoid 输出 s∈[0,1]（g = 1 + blend*(2s-1)）。"""
    z = ((x[:, :policy.mean.numel()] - policy.mean) / policy.std).clamp(-6, 6)
    return torch.sigmoid(policy.out(F.silu(policy.fc(z))))


def policy_target(b, r, t, valid, blend=0.5, n_grid=9):
    """在增益网格上找 IoU 最大的 (g_center, g_size)，返回 sigmoid 目标 (N,2)。整批一次算完。"""
    N = len(b)
    if N == 0:
        return torch.zeros((0, 2), device=b.device), valid
    gs = torch.linspace(1 - blend, 1 + blend, n_grid, device=b.device, dtype=b.dtype)
    g1, g2 = torch.meshgrid(gs, gs, indexing='ij')
    grid = torch.stack([g1.reshape(-1), g2.reshape(-1)], 1)          # (G,2)
    G = grid.shape[0]
    with torch.no_grad():
        rd = r.detach()
        bb = b.repeat(G, 1)
        rr = rd.repeat(G, 1)
        gg = grid.repeat_interleave(N, 0)
        out = apply_gains(bb, rr, gg)                                 # (G*N,5)
        iou = _pair_iou(out, t.repeat(G, 1)).reshape(G, N)            # (G,N)
        iou = torch.where(valid[None, :].expand(G, N), iou,
                          torch.full_like(iou, -1.0))
        best_iou, best_i = iou.max(0)          # max 返回 (values, indices)
        best = grid[best_i.long()]
        tgt = (best - 1.0) / (2.0 * blend) + 0.5
    return tgt, valid & (best_iou > 0)


def _pair_iou(a, b):
    """逐对旋转框 IoU（用 torch 的 box_iou_rotated，逐元素）。"""
    from mmcv.ops import box_iou_rotated
    if len(a) == 0:
        return torch.zeros(0, device=a.device)
    return box_iou_rotated(a.contiguous(), b.contiguous(), aligned=True).flatten()


def refine_forward(image_head, policy, rgb, b, kind='stats', chunk=48, want_targets=None):
    """对一批参考框 b 跑一次精修前向，返回 (losses 需要的中间量)。"""
    p = profiles(rgb, b)
    logits = image_head.logits(p, b)
    r = project(logits, b)
    x = inputs9(features(b, r, logits), statistics(logits), kind)
    return dict(p=p, logits=logits, r=r, x=x, s=policy_sigmoid(policy, x))


def step_loss(model, item, w_boundary=1.0, w_policy=0.5, chunk=48):
    """单个 tile 的 loss。item 来自 RefineDataset。"""
    rgb = item['rgb'].to(next(model.parameters()).device)
    b = item['b'].to(rgb.device)
    t = item['t'].to(rgb.device)
    valid = item['valid'].to(rgb.device)
    frame = item['frame']
    lb = 0.0
    lp = 0.0
    n = 0
    nhit = 0
    for sl in torch.split(torch.arange(len(b), device=b.device), chunk):
        bb, tt, vv = b[sl], t[sl], valid[sl]
        out = refine_forward(model.image_head, model.policy, rgb, bb)
        l1, h = boundary_loss(out['logits'], out['p'], bb, tt, vv, frame)
        tgt, m = policy_target(bb, out['r'], tt, vv, blend=float(model.policy.blend))
        if m.sum() > 0:
            l2 = F.binary_cross_entropy(out['s'][m], tgt[m])
        else:
            l2 = out['s'].sum() * 0.0
        w = len(sl) / max(len(b), 1)
        lb = lb + l1 * w
        lp = lp + l2 * w
        n += len(sl)
        nhit += h
    return w_boundary * lb + w_policy * lp, dict(n_boxes=n, n_hit=nhit,
                                                 boundary=float(lb), policy=float(lp))
