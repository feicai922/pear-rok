"""V9 的零训练可调旋钮：一次前向，任意配置复用。

背景：V9 输出 = apply_gains(b, r, g)，其中
  b = 邻框投票得到的参考框，r = RGB 边界几何读出（V4.1 本体），
  g ∈ [1-blend, 1+blend] = [0.5, 1.5]（blend=0.5），并且 theta 永远取 r 的角度。
即 g=1 时输出 = 纯几何读出 r；g→0 时输出趋近参考框 b。

因此**不需要重训**就有三类安全旋钮：
  1) 全局收缩 out = b + λ·(V9(b) − b)，λ=0 时严格等于输入（可证明不退化）；
  2) 增益收缩 g_eff = 1 + κ·(g−1)，把更新幅度往"纯几何读出"方向收；
  3) 分量开关（只改中心/只改尺寸/不改角度）+ 证据门控（用模块自己的逐边峰值概率）。
"""
from __future__ import annotations

import math

import numpy as np
import torch

from obbdata.canonical import to_canonical


def stage1(inserter, bundle, rgb, limit=-1):
    """跑一次模块前向，缓存 b / r / g / 逐框证据。返回 dict（torch, 已 detach 到 cpu）。"""
    from eps_refiner_v9.deploy import voting_coordinates
    from eps_refiner_v9.refiner import profiles, project
    from eps_refiner_v9.policy9 import inputs9, statistics
    from eps_refiner_v9.evidence8 import features

    from hook.v9_insert import _rgb_to_tensor
    dev = inserter.device
    t_rgb = _rgb_to_tensor(rgb).to(dev)
    t_boxes = torch.from_numpy(bundle.boxes.astype(np.float32)).to(dev)
    t_scores = torch.from_numpy(bundle.scores.astype(np.float32)).to(dev)
    t_labels = torch.from_numpy(bundle.labels.astype(np.int64)).to(dev)
    t_keep = torch.from_numpy(bundle.keep.astype(np.int64)).to(dev)
    lim = int(limit) if limit is not None else -1

    with torch.inference_mode():
        b = voting_coordinates(t_boxes, t_scores, t_labels, t_keep, lim, float(bundle.nms_iou))
        if len(b) == 0:
            return dict(b=b, r=b, g=torch.ones(len(b), 2, device=dev), peak=torch.ones(len(b), device=dev),
                        n=0)
        outs_b, outs_r, outs_g, outs_p = [], [], [], []
        for chunk in b.split(48):
            logits = inserter.refiner.image_head.logits(profiles(t_rgb, chunk), chunk)
            r = project(logits, chunk)
            x = inputs9(features(chunk, r, logits), statistics(logits), inserter.refiner.kind)
            g = inserter.refiner.policy(x)
            if isinstance(g, tuple):          # Gains3 返回 (g, sigma)
                g = g[0]
            prob = logits.softmax(-1)
            peak = prob[..., :17].amax(-1).mean((1, 2))     # 逐框：28 条 trace 的峰值概率均值
            outs_b.append(chunk)
            outs_r.append(r)
            outs_g.append(g)
            outs_p.append(peak)
    return dict(b=torch.cat(outs_b).cpu(), r=torch.cat(outs_r).cpu(),
                g=torch.cat(outs_g).cpu(), peak=torch.cat(outs_p).cpu(), n=len(b))


def stage2(st, lam=1.0, kappa=1.0, use_center=True, use_size=True, use_angle=True,
           gate_tau=None, anchor=None):
    """支持两种增益：2 维（原模块，theta 恒取 r）与 3 维（可弃权，g=0 恒等）。"""
    """把 stage1 的缓存按旋钮合成为输出框（canonical le90 numpy）。

    anchor=None -> 以投票框 b 为锚（λ=0 等价"只做投票"，模块自带语义）；
    anchor=(N,5) -> 以给定框（通常是 survivor 原始框）为锚，此时 **λ=0 严格等于该锚**，
                    这就是"可证明不退化"的插入点。
    """
    b, r, g = st['b'], st['r'], st['g']
    n = len(b)
    if n == 0:
        return np.zeros((0, 5))
    if g.shape[1] == 3:                                   # 三分量可弃权版
        from train.gains3 import apply_gains3
        ge = g.clone()
        if kappa != 1.0:
            ge = 1.0 + kappa * (ge - 1.0)
        if not use_center:
            ge[:, 0] = 0.0
        if not use_size:
            ge[:, 1] = 0.0
        if not use_angle:
            ge[:, 2] = 0.0
        out3 = apply_gains3(b, r, ge)
        base3 = b if anchor is None else torch.from_numpy(np.asarray(anchor, np.float64)).float()[:n]
        dth3 = torch.remainder(out3[:, 4] - base3[:, 4] + math.pi / 2, math.pi) - math.pi / 2
        out3[:, :4] = base3[:, :4] + lam * (out3[:, :4] - base3[:, :4])
        out3[:, 4] = base3[:, 4] + lam * dth3
        if gate_tau is not None:
            keep3 = st['peak'] >= gate_tau
            out3 = torch.where(keep3[:, None], out3, base3)
        return to_canonical(out3.numpy().astype(np.float64), 'le90')
    g_eff = 1.0 + kappa * (g - 1.0)                       # 增益向 1 收
    center = r[:, :2] + (g_eff[:, :1] - 1) * (r[:, :2] - b[:, :2])
    size = (r[:, 2:4] + (g_eff[:, 1:2] - 1) * (r[:, 2:4] - b[:, 2:4])).clamp_min(0.01)
    theta = r[:, 4]
    out = torch.cat([center, size, theta[:, None]], 1)
    if not use_center:
        out[:, :2] = b[:, :2]
    if not use_size:
        out[:, 2:4] = b[:, 2:4]
    if not use_angle:
        out[:, 4] = b[:, 4]
    # 先对 b 做角度收缩（保留旧行为），再在上面按 anchor 二次收缩
    dth = (out[:, 4] - b[:, 4])
    dth = torch.remainder(dth + math.pi / 2, math.pi) - math.pi / 2
    out[:, 4] = b[:, 4] + dth
    base = b if anchor is None else torch.from_numpy(np.asarray(anchor, np.float64)).float()
    base = base[:n]
    dth2 = torch.remainder(out[:, 4] - base[:, 4] + math.pi / 2, math.pi) - math.pi / 2
    out[:, :4] = base[:, :4] + lam * (out[:, :4] - base[:, :4])
    out[:, 4] = base[:, 4] + lam * dth2
    if gate_tau is not None:
        keep = st['peak'] >= gate_tau
        out = torch.where(keep[:, None], out, b)
    o = to_canonical(out.numpy().astype(np.float64), 'le90')
    return o
