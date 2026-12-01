"""PEAR / RoK 命名层与策略层的回归测试（不动任何已训权重）。"""
import sys

import torch

sys.path.insert(0, '/data1/wzh26/code_obb')

from module.pear import (PEARRefiner, PEARRefiner3, load_pear, load_pear_rok,   # noqa: E402
                         weight_path, apply_gains_rok)
from train.rok import (ARMS, apply_rok, rok_arms, scale_gain,                    # noqa: E402
                       set_component_priority)


def test_params():
    assert sum(p.numel() for p in load_pear(101, device='cpu').parameters()) == 13148
    assert sum(p.numel() for p in load_pear_rok(device='cpu').parameters()) == 13165
    return 13148, 13165


def test_weights_resolve():
    p = weight_path(101)
    assert p.endswith('pear_101.pth') or p.endswith('v9_stats_101.pth'), p
    return p


def test_identity_and_readout():
    b = torch.tensor([[100., 100., 40., 20., 0.30]])
    r = torch.tensor([[102., 98., 44., 19., 0.45]])
    assert torch.allclose(apply_rok(b, r, torch.zeros(1, 3)), b, atol=1e-6)
    out = apply_rok(b, r, torch.ones(1, 3))
    assert (out[:, :4] - r[:, :4]).abs().max() < 1e-3
    return True


def test_untrained_is_identity():
    m = load_pear_rok(device='cpu')
    b = torch.tensor([[100., 100., 40., 20., 0.30]])
    r = torch.tensor([[102., 98., 44., 19., 0.45]])
    g, _ = m.policy(torch.randn(1, 19))
    assert (apply_rok(b, r, g) - b).abs().max() < 0.1
    return True


def test_component_priority():
    m = load_pear_rok(device='cpu')
    set_component_priority(m.policy, center=0.6, size=0.1, theta=0.3)
    with torch.no_grad():
        g, _ = m.policy(torch.randn(300, 19))
    mu = g.mean(0)
    assert abs(mu[0] - 0.6) < 0.05 and abs(mu[1] - 0.1) < 0.05 and abs(mu[2] - 0.3) < 0.05, mu
    return [round(float(v), 3) for v in mu]


def test_arms_and_scale():
    b = torch.tensor([[100., 100., 40., 20., 0.30]])
    r = torch.tensor([[104., 96., 44., 24., 0.40]])
    arms = rok_arms(torch.ones(1, 3), b, r)
    assert set(arms) == {a[0] for a in ARMS}
    assert torch.allclose(arms['identity'], b)
    assert torch.allclose(scale_gain(torch.ones(1, 3), 0.0), torch.zeros(1, 3))
    d = {k: round(float((v - b).abs().max()), 3) for k, v in arms.items()}
    assert d['identity'] == 0.0 and d['rok_full'] > 0 and d['rok_lam0.25'] < d['rok_full']
    return d


if __name__ == '__main__':
    print('参数量', test_params())
    print('权重', test_weights_resolve().split('/')[-1])
    print('恒等/读出', test_identity_and_readout())
    print('未训练=恒等', test_untrained_is_identity())
    print('分量先验', test_component_priority())
    print('动作臂', test_arms_and_scale())
    print('ALL PASS')
