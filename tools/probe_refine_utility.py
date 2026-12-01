"""现象实验：V9 的证据本身能不能预测"这个框该不该改"？（决定门控机制是否成立）

在 val split 上用导出的 (b, 匹配目标 t) 重跑 V9 前向，计算：
  Δq   = IoU(r, t) − IoU(b, t)        几何读出比参考框好多少（真值收益）
  Δout = IoU(out,t) − IoU(b, t)       模块实际输出带来的收益
  contrast_i = features() 里那 4 组"只做某一种改动"的似然对比（V9 内部已有，零新增参数）
       (c,s) = (0,1) 不移动 / (2,1) 加倍移动 / (1,0) 不缩放 / (1,2) 加倍缩放
  逐边统计 = statistics() 的 12 维（每边 peak/entropy/hit）

输出：
  1) 按 IoU(b) 分桶的收益分布（是否"高质量框也会被改坏"）
  2) contrast → Δq>0 的判别力（AUC）
  3) 分量消融：只改中心 / 只改尺寸 / 只改角度 的收益（定位伤害来自哪一块）
用法: python tools/probe_refine_utility.py --n 120 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, '/data1/wzh26/code_obb')
sys.path.insert(0, '/data1/wzh26/code_obb/module/V9_stats_release')

from eps_refiner_v9 import V9Refiner                       # noqa: E402
from eps_refiner_v9.deploy import voting_coordinates        # noqa: E402
from eps_refiner_v9.refiner import profiles, project        # noqa: E402
from eps_refiner_v9.evidence8 import features, apply_gains  # noqa: E402
from eps_refiner_v9.policy9 import statistics, inputs9      # noqa: E402
from obbdata.canonical import obb_iou_matrix                # noqa: E402
from train.dataset import RefineDataset                     # noqa: E402


def load_val(shard_dir, n):
    ds = RefineDataset(shard_dir)
    return ds.recs[:n]


VAL_DIR = '/data1/wzh26/data/gzda_v3_human_del/images/val'


def img_of(tile):
    from train.dataset import img_path
    return np.asarray(Image.open(img_path(tile, ((VAL_DIR, '.tif'),))).convert('RGB'))


def pair_iou_batch(a, b):
    a = np.asarray(a, np.float64).reshape(-1, 5)
    b = np.asarray(b, np.float64).reshape(-1, 5)
    if len(a) == 0:
        return np.zeros(0)
    return np.diag(obb_iou_matrix(a, b))


def auc(score, label):
    """score 越大越倾向 label=1 的 AUC（Mann-Whitney）。"""
    score = np.asarray(score, np.float64)
    label = np.asarray(label, bool)
    if label.sum() == 0 or (~label).sum() == 0:
        return None
    order = np.argsort(score)
    ranks = np.empty(len(score), np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    n1, n0 = int(label.sum()), int((~label).sum())
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard-dir', default='/data1/wzh26/code_obb/work_dirs/refiner_val')
    ap.add_argument('--n', type=int, default=120)
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default='/data1/wzh26/code_obb/work_dirs/probe_utility')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')

    model = V9Refiner(fast=False).to(dev).eval()
    import torch as T
    W = '/data1/wzh26/code_obb/module/V9_stats_release/eps_refiner_v9/weights/'
    model.load_state_dict(T.load(W + 'v9_stats_%d.pth' % a.seed, map_location='cpu',
                                 weights_only=True), strict=True)
    other_seed = 103 if a.seed == 101 else 101
    model2 = V9Refiner(fast=False).to(dev).eval()
    model2.load_state_dict(T.load(W + 'v9_stats_%d.pth' % other_seed, map_location='cpu',
                                  weights_only=True), strict=True)

    recs = load_val(a.shard_dir, a.n)
    rows = []
    for i, r in enumerate(recs):
        b = np.asarray(r['b'], np.float64)
        valid = [(k, tv) for k, tv in enumerate(r['t']) if tv is not None]
        if not valid:
            continue
        idx = np.array([k for k, _ in valid])
        t = np.asarray([tv for _, tv in valid], np.float64)
        bb = b[idx]
        rgb = img_of(r['tile'])
        t_rgb = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().to(dev) / 255.0
        tb = torch.from_numpy(bb.astype(np.float32)).to(dev)
        with torch.no_grad():
            p = profiles(t_rgb, tb)
            logits = model.image_head.logits(p, tb)
            r_ = project(logits, tb)
            logits2 = model2.image_head.logits(p, tb)
            r2_ = project(logits2, tb)
            r2 = r2_.cpu().numpy()
            feats = features(tb, r_, logits).cpu().numpy()      # (N,19)
            stats = statistics(logits).cpu().numpy()            # (N,12)
            x = inputs9(features(tb, r_, logits), statistics(logits), 'stats')
            out = apply_gains(tb, r_, model.policy(x)).cpu().numpy()
            centre_only = out.copy(); centre_only[:, 2:4] = bb[:, 2:4]; centre_only[:, 4] = bb[:, 4]
            size_only = out.copy(); size_only[:, :2] = bb[:, :2]; size_only[:, 4] = bb[:, 4]
            theta_only = out.copy(); theta_only[:, :4] = bb[:, :4]
        iou_b = pair_iou_batch(bb, t)
        iou_r = pair_iou_batch(r_.cpu().numpy(), t)
        iou_out = pair_iou_batch(out, t)
        iou_c = pair_iou_batch(centre_only, t)
        iou_s = pair_iou_batch(size_only, t)
        iou_t = pair_iou_batch(theta_only, t)
        r1 = r_.cpu().numpy()
        iou_agree = pair_iou_batch(r1, r2)
        dcen = np.linalg.norm(r1[:, :2] - r2[:, :2], axis=1) / np.sqrt(np.maximum(r1[:, 2] * r1[:, 3], 1e-9))
        dsize = np.abs(np.log(np.maximum(r1[:, 2], 1e-6) / np.maximum(r2[:, 2], 1e-6))) + \
            np.abs(np.log(np.maximum(r1[:, 3], 1e-6) / np.maximum(r2[:, 3], 1e-6)))
        dth = np.abs((r1[:, 4] - r2[:, 4] + np.pi / 2) % np.pi - np.pi / 2)
        for k in range(len(bb)):
            rows.append(dict(tile=r['tile'], iou_b=iou_b[k], iou_r=iou_r[k], iou_out=iou_out[k],
                             iou_center=iou_c[k], iou_size=iou_s[k], iou_theta=iou_t[k],
                             score=r['s'][idx[k]],
                             iou_agree=float(iou_agree[k]), d_center=float(dcen[k]),
                             d_size=float(dsize[k]), d_theta=float(dth[k]),
                             contrast=[float(v) for v in feats[k, 7:19]],
                             side_stats=[float(v) for v in stats[k]]))
        if (i + 1) % 20 == 0:
            print('  %d/%d  %d 框' % (i + 1, len(recs), len(rows)), flush=True)

    R = rows
    iou_b = np.array([x['iou_b'] for x in R])
    dq = np.array([x['iou_r'] - x['iou_b'] for x in R])
    dout = np.array([x['iou_out'] - x['iou_b'] for x in R])
    res = dict(n_boxes=len(R), n_tiles=len({x['tile'] for x in R}))

    # 1) 分桶收益
    buckets = [(0, .3), (.3, .5), (.5, .6), (.6, .7), (.7, .8), (.8, .9), (.9, 1.01)]
    tab = []
    for lo, hi in buckets:
        m = (iou_b >= lo) & (iou_b < hi)
        if m.sum() == 0:
            continue
        tab.append(dict(bucket='[%.2f,%.2f)' % (lo, hi), n=int(m.sum()),
                        dq_r=round(float(dq[m].mean()), 4),
                        frac_r_better=round(float((dq[m] > 0).mean()), 3),
                        dout=round(float(dout[m].mean()), 4),
                        frac_out_better=round(float((dout[m] > 0).mean()), 3)))
    res['by_initial_iou'] = tab

    # 2) 分量消融
    comp = {}
    for k, nm in (('iou_center', '只改中心'), ('iou_size', '只改尺寸'), ('iou_theta', '只改角度'),
                  ('iou_out', '全量输出'), ('iou_r', '纯几何读出 r')):
        v = np.array([x[k] for x in R]) - iou_b
        comp[nm] = dict(mean=round(float(v.mean()), 4),
                        frac_better=round(float((v > 0).mean()), 3),
                        frac_worse=round(float((v < 0).mean()), 3))
    res['component_ablation'] = comp

    # 3) 证据 → 该不该改 的判别力（AUC）
    y = (dq > 0).astype(int)
    names = ['c(0,1) mean', 'c(0,1) min', 'c(0,1) rms', 'c(2,1) mean', 'c(2,1) min', 'c(2,1) rms',
             'c(1,0) mean', 'c(1,0) min', 'c(1,0) rms', 'c(1,2) mean', 'c(1,2) min', 'c(1,2) rms']
    C = np.array([x['contrast'] for x in R])
    res['auc'] = {nm: (round(auc(C[:, j], y), 3) if auc(C[:, j], y) is not None else None)
                  for j, nm in enumerate(names)}
    S = np.array([x['side_stats'] for x in R])
    res['auc_side_stats'] = {('s%d' % j): round(auc(S[:, j], y), 3) for j in range(S.shape[1])}
    res['base_rate'] = round(float(y.mean()), 3)
    # 4) 零训练信号源：双权重一致性 / 分数
    sig = {}
    for key, sign in (('iou_agree', 1), ('d_center', -1), ('d_size', -1), ('d_theta', -1),
                      ('score', 1), ('iou_b', 1)):
        v = sign * np.array([x[key] for x in R])
        sig[key] = round(auc(v, y), 3)
        sig['|' + key] = round(auc(np.abs(np.array([x[key] for x in R])), (np.abs(dq) > 0.01).astype(int)), 3)
    res['zero_shot_signals'] = sig
    # 5) 用一致性做门控的效果（只在高一致框上做 center-only 更新）
    iou_agree = np.array([x['iou_agree'] for x in R])
    dcen = np.array([x['d_center'] for x in R])
    gate_rows = []
    for tau in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        g = iou_agree >= tau
        v = np.array([x['iou_center'] for x in R]) - iou_b
        eff = np.where(g, v, 0.0)
        gate_rows.append(dict(tau=tau, pass_rate=round(float(g.mean()), 3),
                              dq=round(float(eff.mean()), 4),
                              frac_better=round(float((eff > 0).mean()), 3),
                              frac_worse=round(float((eff < 0).mean()), 3)))
    res['agreement_gate_center_only'] = gate_rows
    gate_rows2 = []
    for tau in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        g = iou_agree >= tau
        v = np.array([x['iou_r'] for x in R]) - iou_b
        eff = np.where(g, v, 0.0)
        gate_rows2.append(dict(tau=tau, pass_rate=round(float(g.mean()), 3),
                               dq=round(float(eff.mean()), 4),
                               frac_better=round(float((eff > 0).mean()), 3),
                               frac_worse=round(float((eff < 0).mean()), 3)))
    res['agreement_gate_full_r'] = gate_rows2

    json.dump(res, open(os.path.join(a.out, 'utility.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1)[:2600])
    print('->', os.path.join(a.out, 'utility.json'))


if __name__ == '__main__':
    main()
