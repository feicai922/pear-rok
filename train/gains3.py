"""L1 结构修复：**可弃权的三分量增益**（Refine-or-Keep）。

原模块的两处结构性缺陷（已用数值验证）：
  · `apply_gains` 的 theta 永远取 r —— 角度不受增益控制，无法"不动"；
  · `g = 1 + blend*(2σ-1)`，blend=0.5 → g ∈ [0.5,1.5]，**永远到不了 0**（g=0 才是恒等）。

本文件把增益改成 3 分量 (center, size, θ)、范围 [0,2]（blend=1），并让 θ 也过增益：
    out = b + g ⊙ (r − b)        （θ 分量按 π 周期折回后插值）
于是：
    g=(0,0,0) → **精确等于 b（可证明的恒等）**
    g=(1,1,1) → 纯几何读出 r
    中间任意 → 部分采纳；单分量 = 只改中心 / 只改尺寸 / 只改角度
参数：354 → 371（fc 320 + out 16×3+3），总参数 13,148 → 13,165。
初始化：out.bias 置 −6 → g≈0.005 ≈ 恒等 —— **未训练/坏掉的权重也不可能改坏框**。

注意：`out` 层从 2 维变 3 维后，原权重**无法无损热启动**（sigmoid 反函数非线性），
所以策略头从零训；边界网络（12,794）可直接从发布权重初始化。
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from eps_refiner_v9.policy9 import Refiner


class Gains3(nn.Module):
    """19→16→3 的增益头；g = 1 + blend*(2σ-1)，blend=1 → g∈[0,2]（含 0=恒等）。"""

    def __init__(self, n=19, blend=1.0, init_bias=-6.0):
        super().__init__()
        self.fc = nn.Linear(n, 16)
        self.out = nn.Linear(16, 3)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, float(init_bias))
        self.register_buffer('mean', torch.zeros(n))
        self.register_buffer('std', torch.ones(n))
        self.register_buffer('blend', torch.tensor(float(blend)))

    def forward(self, x):
        z = ((x[:, :self.mean.numel()] - self.mean) / self.std).clamp(-6, 6)
        s = torch.sigmoid(self.out(F.silu(self.fc(z))))          # (N,3) ∈(0,1)
        g = 1.0 + self.blend * (2.0 * s - 1.0)                   # (N,3)
        return g, s

    @torch.no_grad()
    def set_init_gain(self, value):
        """把初始增益设成指定值（0=恒等，1=纯几何读出）。value=0 时用 −12 近似 0。"""
        v = float(value)
        a = 12.0 if v <= 0 else float(torch.logit(torch.tensor(v / (2.0 * float(self.blend)))
                                                  .clamp(1e-4, 1 - 1e-4)))
        a = -a if v <= 0 else a
        nn.init.constant_(self.out.bias, a)
        return a


def apply_gains3(b, r, g):
    """b/r: (N,5) canonical；g: (N,3) → out = b + g⊙(r−b)（θ 按 π 折回）。"""
    center = b[:, :2] + g[:, :1] * (r[:, :2] - b[:, :2])
    size = (b[:, 2:4] + g[:, 1:2] * (r[:, 2:4] - b[:, 2:4])).clamp_min(0.01)
    dth = torch.remainder(r[:, 4:5] - b[:, 4:5] + math.pi / 2, math.pi) - math.pi / 2
    theta = b[:, 4:5] + g[:, 2:3] * dth
    return torch.cat((center, size, theta), 1)


class V9Refiner3(Refiner):
    """三分量可弃权版；推理接口与 V9Refiner 完全一致（fast 路径未实现）。"""

    def __init__(self, blend=1.0, init_bias=-6.0):
        super().__init__(kind='stats', fast=False)
        self.policy = Gains3(19, blend=blend, init_bias=init_bias)

    @torch.inference_mode()
    def forward(self, rgb, boxes, scores, classes, keep, limit, nms_threshold):
        from eps_refiner_v9.deploy import voting_coordinates
        from eps_refiner_v9.refiner import profiles, project
        from eps_refiner_v9.policy9 import inputs9, statistics
        from eps_refiner_v9.evidence8 import features

        vote = voting_coordinates(boxes, scores, classes, keep, limit, nms_threshold)
        if not len(vote):
            return vote.clone()
        if (rgb.ndim != 3 or rgb.shape[0] != 3 or rgb.dtype != torch.float32
                or vote.dtype != torch.float32 or rgb.device != vote.device):
            raise ValueError('Expected same-device float32 RGB and boxes')
        out = []
        for b in vote.split(48):
            logits = self.image_head.logits(profiles(rgb, b), b)
            r = project(logits, b)
            x = inputs9(features(b, r, logits), statistics(logits), self.kind)
            g, _ = self.policy(x)
            out.append(apply_gains3(b, r, g))
        return torch.cat(out)


def load_refiner3(checkpoint=None, init_from=None, device='cpu', blend=1.0, init_bias=-6.0):
    """构造 V9Refiner3。

    init_from: 发布包里的 v9_stats_*.pth —— 只取 boundary 网络（12,794 参数）做初始化；
    checkpoint: 训练产物（含 policy）—— 全量严格加载。
    """
    m = V9Refiner3(blend=blend, init_bias=init_bias)
    if init_from:
        sd = torch.load(init_from, map_location='cpu', weights_only=True)
        ih = {k[len('image_head.'):]: v for k, v in sd.items() if k.startswith('image_head.')}
        m.image_head.load_state_dict(ih, strict=True)
    if checkpoint:
        m.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True),
                          strict=True)
    return m.to(device).eval()
