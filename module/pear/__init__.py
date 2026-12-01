"""PEAR — Post-nms Edge-Aware Refiner（后处理边界证据精修器）。

对外只用这个名字；底层实现仍来自冻结交付包 `module/V9_stats_release/eps_refiner_v9`
（历史来源，仅在 provenance 里提及）。本包是**纯 shim**：不改任何权重、不改任何数值。

两个形态：
    PEARRefiner      原 2 分量增益（13,148 参数）—— 角度恒取几何读出，无法弃权
    PEARRefiner3     3 分量可弃权增益（13,165 参数）—— 配合 RoK 策略使用，
                     g=(0,0,0) 精确等于输入框（未训练默认即如此）

用法：
    from module.pear import load_pear, load_pear_rok
    m = load_pear(seed=101, device='cuda')                 # 评测/推理
    m = load_pear_rok(checkpoint='...', device='cuda')     # 训后可弃权版
    out = m(rgb, boxes, scores, classes, keep, limit, nms_thr)
"""
from __future__ import annotations

import os
import os.path as osp
import sys

_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
_V9 = osp.join(_ROOT, 'V9_stats_release')
if _V9 not in sys.path:
    sys.path.insert(0, _V9)
_CODE = osp.dirname(_ROOT)
if _CODE not in sys.path:
    sys.path.insert(0, _CODE)

from eps_refiner_v9 import V9Refiner, load_refiner                    # noqa: E402
from eps_refiner_v9.deploy import voting_coordinates                   # noqa: E402
from eps_refiner_v9.evidence8 import apply_gains                       # noqa: E402
from train.gains3 import V9Refiner3, Gains3, apply_gains3, load_refiner3  # noqa: E402

# 对外名字
PEARRefiner = V9Refiner
PEARRefiner3 = V9Refiner3
PEARGains = Gains3
apply_gains_pear = apply_gains
apply_gains_rok = apply_gains3

WEIGHTS = osp.join(osp.dirname(osp.abspath(__file__)), 'weights')
_LEGACY = osp.join(_V9, 'eps_refiner_v9', 'weights')


def weight_path(seed=101):
    """PEAR 权重路径：优先 module/pear/weights/pear_<seed>.pth，回退历史文件名。"""
    p = osp.join(WEIGHTS, 'pear_%d.pth' % seed)
    if osp.exists(p):
        return p
    return osp.join(_LEGACY, 'v9_stats_%d.pth' % seed)


def load_pear(seed=101, device='cpu', fast=False, checkpoint=None):
    """2 分量版 PEAR（原接口，13,148 参数）。"""
    if checkpoint is None:
        checkpoint = None
    return load_refiner(encoder_seed=seed, device=device, fast=fast, checkpoint=checkpoint)


def load_pear_rok(checkpoint=None, init_from=None, device='cpu', blend=1.0, init_bias=-6.0):
    """3 分量可弃权版 PEAR（RoK 策略用，13,165 参数）。

    init_from: 从 PEAR 的发布权重初始化**边界网络**（12,794），策略头从零（bias=−6 → 恒等）；
    checkpoint: 训练产物（含策略头），全量严格加载。
    """
    if init_from is None and checkpoint is None:
        init_from = weight_path(101)
    return load_refiner3(checkpoint=checkpoint, init_from=init_from, device=device,
                         blend=blend, init_bias=init_bias)


__all__ = ['PEARRefiner', 'PEARRefiner3', 'PEARGains', 'apply_gains_pear', 'apply_gains_rok',
           'voting_coordinates', 'load_pear', 'load_pear_rok', 'weight_path', 'WEIGHTS']
