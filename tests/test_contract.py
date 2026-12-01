"""契约自测：offset 等价性 / 候选展平 / ENR / λ=0 恒等 / 往返。
用 python -m tests.test_contract 或直接运行。
"""
import numpy as np

from obbdata.canonical import obb_iou_matrix, to_canonical
from hook.bundle import hard_nms_rotated, bundle_from_pool
from hook.adapters import flatten_candidates, enr_from_ultralytics


def _rand(n, seed=0, classes=2):
    rng = np.random.RandomState(seed)
    b = np.stack([rng.uniform(50, 950, n), rng.uniform(50, 950, n), rng.uniform(20, 150, n),
                  rng.uniform(20, 150, n), rng.uniform(-1.5, 1.5, n)], 1)
    b = to_canonical(b, 'unordered')
    s = rng.uniform(0.05, 1.0, n)
    l = rng.randint(0, classes, n)
    return b, s, l


def test_offset_equivalence():
    """mmrotate 0.x 的「按 label 平移后做一次类无关 NMS」== 「同类硬 NMS」。"""
    b, s, l = _rand(300, seed=1)
    keep_cls = hard_nms_rotated(b, s, l, 0.1)
    # 类无关：把不同类的中心推开 max_coord+1
    max_coord = b[:, :2].max() + b[:, 2:4].max()
    bo = b.copy()
    bo[:, :2] += (l * (max_coord + 1))[:, None]
    keep_agn = hard_nms_rotated(bo, s, np.zeros(len(b), np.int64), 0.1)
    assert set(map(int, keep_cls)) == set(map(int, keep_agn)), (
        'offset NMS 与同类硬 NMS 不等价: %d vs %d' % (len(keep_cls), len(keep_agn)))
    return len(keep_cls)


def test_flatten():
    n, C = 50, 3
    rng = np.random.RandomState(2)
    mb = rng.uniform(0, 500, (n, 5))
    ms = rng.uniform(0, 1, (n, C + 1))
    b, s, l = flatten_candidates(mb, ms, 0.5)
    expect = (ms[:, :-1] > 0.5).sum()
    assert len(s) == expect, (len(s), expect)
    assert set(np.unique(l)).issubset(set(range(C)))
    return len(s)


def test_enr_and_identity():
    d = np.zeros((20, 7))
    rng = np.random.RandomState(3)
    d[:, 0] = rng.uniform(100, 900, 20); d[:, 1] = rng.uniform(100, 900, 20)
    d[:, 2] = rng.uniform(20, 120, 20); d[:, 3] = rng.uniform(20, 120, 20)
    d[:, 4] = rng.uniform(-0.78, 2.35, 20)      # ultralytics 区间
    d[:, 5] = rng.uniform(0.01, 1, 20); d[:, 6] = 0
    bd = enr_from_ultralytics(d, frame=(1024, 1024), group_iou=0.1)
    assert len(bd.keep) <= len(bd.boxes)
    assert not bd.check(), bd.check()
    return len(bd.boxes), len(bd.keep)


def test_lambda0_identity():
    """stage2(λ=0, anchor=survivor) 必须严格等于 survivor。"""
    import torch
    from hook.v9_knobs import stage2
    rng = np.random.RandomState(4)
    n = 7
    b = torch.from_numpy(to_canonical(np.stack([rng.uniform(100, 900, n), rng.uniform(100, 900, n),
                                                rng.uniform(20, 100, n), rng.uniform(20, 100, n),
                                                rng.uniform(-1.5, 1.5, n)], 1), 'unordered')).float()
    st = dict(b=b, r=b + 3.0, g=torch.full((n, 2), 1.4), peak=torch.full((n,), 0.6), n=n)
    out = stage2(st, lam=0.0, anchor=b.numpy())
    assert np.abs(out - b.numpy()).max() < 1e-4, np.abs(out - b.numpy()).max()
    return float(np.abs(out - b.numpy()).max())


if __name__ == '__main__':
    print('offset 等价性: %d 个 keep 一致' % test_offset_equivalence())
    print('候选展平: %d 条通过阈值' % test_flatten())
    print('ENR: 候选 %d -> survivors %d' % test_enr_and_identity())
    print('λ=0 恒等: 最大偏差 %.2e' % test_lambda0_identity())
    print('ALL PASS')
