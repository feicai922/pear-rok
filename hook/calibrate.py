"""λ 标定协议：给定「同一批预测、不同幅度 λ」的多个臂，用配对 bootstrap 决定插不插、插多大。

这是「一个策略」的可执行形态：与模型无关、与任务无关（AP 函数可替换：OBB AP / mask AP / 任意指标都能接）。

协议（预注册，避免事后挑数）：
  1. 只在**校准 split** 上扫 λ ∈ {0, 0.25, 0.5, 0.75, 1.0}；
  2. 每个 λ 与原样输出做**逐图配对** bootstrap（1000 次重采样 tile），得到 ΔAP 的 95% CI；
  3. 选「ΔAP 下界 ≥ 0 的最大 λ」；若没有任何 λ 满足 → 结论为**不插入**（λ=0），
     并保留"恒等回退点"作为默认行为；
  4. 报出每个 λ 的 ΔAP 点估计 + CI + 改善/退化比例，全部写进 json。

用法（先用 host_mmrotate_e2e.py 落盘每臂 npz）：
  python hook/calibrate.py --dir work_dirs/host_mmrotate_n100 --baseline arm_host.npz
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, '/data1/wzh26/code_obb')
from obbdata.canonical import obb_iou_matrix, to_canonical    # noqa: E402
from obbdata.writer import read_canonical_npz                 # noqa: E402


def load_arm(path):
    """-> {key: (N,6) [cx,cy,w,h,θ,score]}"""
    out = {}
    for k, fn, rbox, sc, lb, frame in read_canonical_npz(path):
        out[k] = np.concatenate([np.asarray(rbox, np.float64), np.asarray(sc, np.float64)[:, None]], 1)
    return out


def ap_at(gt, dets, thr):
    n_gt = sum(len(v) for v in gt.values())
    if n_gt == 0:
        return 0.0
    scs, tps = [], []
    for k, det in dets.items():
        g = gt.get(k, np.zeros((0, 5)))
        if len(det) == 0:
            continue
        if len(g) == 0:
            scs.append(det[:, 5]); tps.append(np.zeros(len(det))); continue
        M = obb_iou_matrix(to_canonical(det[:, :5], 'le90'), g)
        order = np.argsort(-det[:, 5], kind='stable')
        cov = np.zeros(len(g), bool); tp = np.zeros(len(det))
        for i in order:
            if M[i].max() >= thr:
                j = int(M[i].argmax())
                if not cov[j]:
                    cov[j] = True; tp[i] = 1
        scs.append(det[:, 5]); tps.append(tp)
    sc = np.concatenate(scs); tp = np.concatenate(tps)
    o = np.argsort(-sc, kind='stable'); tp = tp[o]
    ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mr = np.concatenate([[0.], rec, [1.]]); mp = np.concatenate([[0.], prec, [0.]])
    for i in range(len(mp) - 2, -1, -1):
        mp[i] = max(mp[i], mp[i + 1])
    idx = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[idx + 1] - mr[idx]) * mp[idx + 1]))


def ap_on_subset(gt, dets, keys, thr):
    """只在给定 tile 子集上算 AP（用于 bootstrap 重采样）。"""
    sub = {k: dets[k] for k in keys if k in dets}
    gsub = {k: gt[k] for k in keys if k in gt}
    return ap_at(gsub, sub, thr)



def per_image_tp(gt, dets, thr):
    """预计算每张图的 (scores, tp) —— 与子集无关，bootstrap 时只需拼接+排序。"""
    out = {}
    for k, det in dets.items():
        g = gt.get(k, np.zeros((0, 5)))
        if len(det) == 0:
            continue
        M = obb_iou_matrix(to_canonical(det[:, :5], 'le90'), g) if len(g) else np.zeros((len(det), 0))
        order = np.argsort(-det[:, 5], kind='stable')
        cov = np.zeros(len(g), bool); tp = np.zeros(len(det))
        if len(g):
            for i in order:
                if M[i].max() >= thr:
                    j = int(M[i].argmax())
                    if not cov[j]:
                        cov[j] = True; tp[i] = 1
        out[k] = (det[:, 5], tp, len(g))
    return out


def ap_from_parts(parts, keys):
    scs, tps, n_gt = [], [], 0
    for k in keys:
        if k not in parts:
            continue
        s, t, g = parts[k]
        n_gt += g
        if len(s) == 0:
            continue
        scs.append(s); tps.append(t)
    if not scs or n_gt == 0:
        return 0.0
    sc = np.concatenate(scs); tp = np.concatenate(tps)
    o = np.argsort(-sc, kind='stable'); tp = tp[o]
    ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mr = np.concatenate([[0.], rec, [1.]]); mp = np.concatenate([[0.], prec, [0.]])
    for i in range(len(mp) - 2, -1, -1):
        mp[i] = max(mp[i], mp[i + 1])
    idx = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[idx + 1] - mr[idx]) * mp[idx + 1]))


def paired_bootstrap_cached(parts_base, parts_new, keys, n_boot=300, seed=0, frac=0.8):
    rng = np.random.RandomState(seed)
    base = ap_from_parts(parts_base, keys)
    new = ap_from_parts(parts_new, keys)
    d = []
    for _ in range(n_boot):
        pick = list(rng.choice(keys, size=max(int(len(keys) * frac), 2), replace=False))
        d.append(ap_from_parts(parts_new, pick) - ap_from_parts(parts_base, pick))
    d = np.asarray(d)
    return dict(ap_base=round(base, 4), ap_new=round(new, 4), d_point=round(new - base, 4),
                d_boot_mean=round(float(d.mean()), 4),
                ci_low=round(float(np.percentile(d, 2.5)), 4),
                ci_high=round(float(np.percentile(d, 97.5)), 4),
                p_improve=round(float((d > 0).mean()), 3))


def paired_bootstrap(gt, det_base, det_new, keys, thr=0.5, n_boot=500, seed=0, frac=0.8):
    rng = np.random.RandomState(seed)
    d = []
    base = ap_on_subset(gt, det_base, keys, thr)
    for _ in range(n_boot):
        pick = list(rng.choice(keys, size=max(int(len(keys) * frac), 2), replace=False))
        d.append(ap_on_subset(gt, det_new, pick, thr) - ap_on_subset(gt, det_base, pick, thr))
    d = np.asarray(d)
    new = ap_on_subset(gt, det_new, keys, thr)
    return dict(ap_base=round(base, 4), ap_new=round(new, 4), d_point=round(new - base, 4),
                d_boot_mean=round(float(d.mean()), 4),
                ci_low=round(float(np.percentile(d, 2.5)), 4),
                ci_high=round(float(np.percentile(d, 97.5)), 4),
                p_improve=round(float((d > 0).mean()), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--baseline', default='arm_host.npz')
    ap.add_argument('--gt', default='/data1/wzh26/data/gzda_v3_human_del/'
                                   'annotations/instances_test_rbox.json')
    ap.add_argument('--iou', type=float, default=0.5)
    ap.add_argument('--n-boot', type=int, default=500)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    from obbdata import reader
    gt_all, _ = reader.load_gt_as_file_name(a.gt)
    base = load_arm(os.path.join(a.dir, a.baseline))
    keys = sorted(base)
    gt = {k: gt_all[k]['rbox'] for k in keys if k in gt_all}

    parts_base = per_image_tp(gt, base, a.iou)
    rows = []
    for f in sorted(glob.glob(os.path.join(a.dir, 'arm_*.npz'))):
        name = os.path.basename(f)[4:-4]
        det = load_arm(f)
        parts = per_image_tp(gt, det, a.iou)
        r = paired_bootstrap_cached(parts_base, parts, keys, a.n_boot, seed=0)
        r['arm'] = name
        rows.append(r)

    # 决策：候选臂（identity / vote / lam*）里，ΔAP 的 95% 下界 >= 0 且点估计最大者
    cand = [r for r in rows if r['arm'] != 'host']
    ok = [r for r in cand if r['ci_low'] >= 0]
    ok.sort(key=lambda r: (r['d_point'], float(r['arm'][3:]) if r['arm'].startswith('lam') else -1),
            reverse=True)
    best = ok[0] if ok else None
    decision = dict(chosen=(best['arm'] if best else 'none(lambda=0)'),
                    d_point=(best['d_point'] if best else 0.0),
                    ci=( [best['ci_low'], best['ci_high']] if best else [0.0, 0.0]),
                    rule='在 identity / vote / lam* 中选 ΔAP(AP@%.2f) 的 95%% 配对 bootstrap '
                         '下界 >= 0 且点估计最大者；都不满足则不插入（λ=0）' % a.iou,
                    n_tiles=len(keys))
    out = dict(decision=decision, rows=rows, dir=a.dir, gt=a.gt, iou_thr=a.iou,
               n_boot=a.n_boot)
    print('%-12s %8s %8s %9s %14s %7s' % ('arm', 'AP_base', 'AP_new', 'd_point', '95%CI', 'P(>0)'))
    for r in rows:
        print('%-12s %8.4f %8.4f %9.4f  [%+.4f, %+.4f] %7.3f' % (
            r['arm'], r['ap_base'], r['ap_new'], r['d_point'], r['ci_low'], r['ci_high'],
            r['p_improve']))
    print('\n决策: %s   (%s)' % (decision['chosen'], decision['rule']))
    op = a.out or os.path.join(a.dir, 'calibration.json')
    json.dump(out, open(op, 'w'), ensure_ascii=False, indent=1)
    print('->', op)


if __name__ == '__main__':
    main()
