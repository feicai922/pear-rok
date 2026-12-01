"""三分量可弃权增益（L1 结构修复）的单元测试。

要证明的四件事：
  1. g=(0,0,0) 精确恒等（含角度）—— 原模块做不到；
  2. g=(1,1,1) 等于纯几何读出 r（角度按 π 周期）；
  3. 未训练（out.bias=-6）的 V9Refiner3 ≈ 恒等（坏权重也改不坏框）；
  4. 参数量 13,165（354→371），且能加载发布的 boundary 网络、梯度可达。
"""
import math
import sys

import numpy as np
import torch

sys.path.insert(0, '/data1/wzh26/code_obb')
sys.path.insert(0, '/data1/wzh26/code_obb/module/V9_stats_release')

from train.gains3 import Gains3, apply_gains3, V9Refiner3, load_refiner3   # noqa: E402
from eps_refiner_v9.evidence8 import apply_gains                          # noqa: E402

W101 = '/data1/wzh26/code_obb/module/V9_stats_release/eps_refiner_v9/weights/v9_stats_101.pth'


def _boxes(n=8, seed=0):
    rng = np.random.RandomState(seed)
    b = torch.tensor(np.stack([rng.uniform(50, 900, n), rng.uniform(50, 900, n),
                               rng.uniform(20, 120, n), rng.uniform(20, 120, n),
                               rng.uniform(-1.5, 1.5, n)], 1), dtype=torch.float32)
    r = torch.tensor(np.stack([rng.uniform(50, 900, n), rng.uniform(50, 900, n),
                               rng.uniform(20, 120, n), rng.uniform(20, 120, n),
                               rng.uniform(-1.5, 1.5, n)], 1), dtype=torch.float32)
    return b, r


def test_identity_at_zero_gain():
    b, r = _boxes()
    g = torch.zeros(len(b), 3)
    out = apply_gains3(b, r, g)
    assert torch.allclose(out, b, atol=1e-6), (out - b).abs().max()
    return float((out - b).abs().max())


def test_readout_at_unit_gain():
    b, r = _boxes()
    g = torch.ones(len(b), 3)
    out = apply_gains3(b, r, g)
    d = (out[:, :4] - r[:, :4]).abs().max()
    dth = torch.remainder(out[:, 4] - r[:, 4] + math.pi / 2, math.pi) - math.pi / 2
    assert d < 1e-3 and dth.abs().max() < 1e-6, (d, dth.abs().max())   # float32 精度
    return float(max(d, dth.abs().max()))


def test_original_module_cannot_abstain():
    """对照组：原 apply_gains 在 g=0 时角度仍来自 r → 不是恒等。"""
    b, r = _boxes()
    out = apply_gains(b, r, torch.zeros(len(b), 2))
    dpos = (out[:, :4] - b[:, :4]).abs().max()
    dth = (out[:, 4] - b[:, 4]).abs().max()
    assert dpos < 1e-3 and dth > 1e-2, (dpos, dth)   # 中心/尺寸回到 b，但角度仍是 r
    return float(dth)


def test_param_count():
    m = V9Refiner3()
    tot = sum(p.numel() for p in m.parameters())
    pol = sum(p.numel() for p in m.policy.parameters())
    img = sum(p.numel() for p in m.image_head.parameters())
    assert (tot, pol, img) == (13165, 371, 12794), (tot, pol, img)
    return tot, pol


def test_untrained_is_identity():
    """未训练时（bias=-6）整条链路输出应≈输入：坏权重也不会改坏框。"""
    m = V9Refiner3(init_bias=-6.0).eval()
    b, _ = _boxes(6, seed=3)
    rgb = torch.rand(3, 256, 256)
    boxes = torch.stack([b[:, 0] * 0.25 + 40, b[:, 1] * 0.25 + 40,
                         b[:, 2] * 0.25, b[:, 3] * 0.25, b[:, 4]], 1)
    scores = torch.linspace(0.9, 0.4, len(boxes))
    labels = torch.zeros(len(boxes), dtype=torch.long)
    keep = torch.arange(len(boxes))
    with torch.no_grad():
        out = m(rgb, boxes, scores, labels, keep, -1, 0.1)
    dpos = (out[:, :4] - boxes[:, :4]).abs().max().item()
    dth = (out[:, 4] - boxes[:, 4]).abs().max().item()
    assert dpos < 0.5 and dth < 0.02, (dpos, dth)
    return float(dpos), float(dth)


def test_load_released_boundary_and_grad():
    m = V9Refiner3()
    sd = torch.load(W101, map_location='cpu', weights_only=True)
    ih = {k[len('image_head.'):]: v for k, v in sd.items() if k.startswith('image_head.')}
    m.image_head.load_state_dict(ih, strict=True)
    x = torch.randn(4, 19)
    g, s = m.policy(x)
    loss = ((g - 1) ** 2).mean()
    loss.backward()
    gp = [p.grad.abs().sum().item() for p in m.policy.parameters() if p.grad is not None]
    assert len(gp) > 0 and sum(gp) > 0
    return round(float(loss), 4), round(float(sum(gp)), 4)


if __name__ == '__main__':
    print('g=0 恒等偏差      %.2e' % test_identity_at_zero_gain())
    print('g=1 等于 r 偏差    %.2e' % test_readout_at_unit_gain())
    print('原模块 g=0 的角度差 %.4f rad（证明不能弃权）' % test_original_module_cannot_abstain())
    tot, pol = test_param_count()
    print('参数量 total=%d (policy=%d)' % (tot, pol))
    dpos, dth = test_untrained_is_identity()
    print('未训练 ≈ 恒等     位置 %.4f px / 角度 %.4f rad' % (dpos, dth))
    l, g = test_load_released_boundary_and_grad()
    print('加载发布 boundary + 反向 ok  loss=%.4f gradsum=%.3f' % (l, g))
    print('ALL PASS')
