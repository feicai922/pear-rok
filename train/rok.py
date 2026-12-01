"""RoK — Refine-or-Keep（可弃权精修策略）。

PEAR 负责"看得准"（给出复尺结果 r 与参考框 b），RoK 负责"敢不敢动、动多少"。
本文件是策略的唯一出口，包含四件事：

1) 动作空间：g ∈ {0, 0.5, 1, 1.5}³（中心/尺寸/朝向），**g=0 是精确恒等**；
2) 目标构造：在动作网格上算 IoU，取 softmax 加权期望作为软目标（`policy_target3`）；
3) 分量先验：`set_component_priority()` 把某个分量的初始增益压向"少动"——
   实测尺寸分量最危险（63.7% 的框被改坏），中心无偏，朝向中性；
4) 校准臂表：`ARMS` 与 `rok_arms()` 给出可直接跑预注册 bootstrap 的候选臂集合。

命名对照（历史）：本策略早期写作 "Refine-or-Keep / 三分量可弃权增益"，
旧权重与日志里仍可见 `v9_*` / `g3_*` 前缀，二者等价。
"""
from __future__ import annotations

import torch

from train.gains3 import apply_gains3
from train.losses3 import GRID, action_grid, policy_target3, step_loss3   # noqa: F401

IDENTITY = (0.0, 0.0, 0.0)      # 弃权
READOUT = (1.0, 1.0, 1.0)       # 完全采纳几何读出
CENTER_ONLY = (1.0, 0.0, 0.0)   # 只改中心（实测无偏）
SIZE_ONLY = (0.0, 1.0, 0.0)     # 只改尺寸（实测最危险，仅作消融）

# 预注册候选臂：(名字, 动作/增益函数描述)
ARMS = [
    ('identity', 'g=0，恒等（不插）'),
    ('vote', '只用投票参考框 b，不做图像精修'),
    ('rok_full', 'g 由训练后的策略头给出（λ=1）'),
    ('rok_lam0.50', 'g 整体收缩 50%'),
    ('rok_lam0.25', 'g 整体收缩 75%'),
    ('rok_center', '只采纳中心分量'),
    ('rok_center_lam0.50', '只采纳中心分量并收缩 50%'),
]


def apply_rok(b, r, g):
    """RoK 的动作解码：out = b + g⊙(r−b)，θ 按 π 周期折回。"""
    return apply_gains3(b, r, g)


def scale_gain(g, lam=1.0, kappa=1.0):
    """整体收缩：g' = 1 + kappa*(λ*g − 1)（λ=0 → 恒等）。"""
    return 1.0 + kappa * (lam * g - 1.0)


@torch.no_grad()
def set_component_priority(policy, center=0.0, size=0.0, theta=0.0):
    """把三个分量的初始增益设成指定值（0=默认不动，1=直接采纳读出）。

    RoK 的"分量不对称先验"就落在这里：size 默认压到 0、center 可以给 0.5~1。
    """
    import math
    vals = [float(center), float(size), float(theta)]
    blend = float(policy.blend)
    bias = []
    for v in vals:
        # g = 1 + blend*(2σ-1)  →  σ = (g - 1 + blend) / (2*blend)
        s = (v - 1.0 + blend) / (2.0 * blend)
        s = max(min(s, 1 - 1e-4), 1e-4)
        bias.append(math.log(s / (1 - s)))
    policy.out.bias.copy_(torch.tensor(bias, dtype=policy.out.bias.dtype))
    return bias


def rok_arms(g, b, r, lams=(0.25, 0.5)):
    """按 ARMS 生成各臂的输出框（g 由策略头给出，b/r 为参考框与读出）。"""
    out = {}
    import torch as T
    zeros = T.zeros_like(g)
    out['identity'] = b.clone()
    out['vote'] = b.clone()
    out['rok_full'] = apply_rok(b, r, g)
    for lam in lams:
        out['rok_lam%.2f' % lam] = apply_rok(b, r, scale_gain(g, lam))
    gc = zeros.clone(); gc[:, 0] = g[:, 0]
    out['rok_center'] = apply_rok(b, r, gc)
    gcl = scale_gain(gc, 0.5)
    out['rok_center_lam0.50'] = apply_rok(b, r, gcl)
    return out
