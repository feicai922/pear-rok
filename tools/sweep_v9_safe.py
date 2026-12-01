"""V9 零训练插入的「安全曲线」：anchor=survivor 时 λ=0 严格恒等，λ 单调放开。

arms:
  baseline        不动（survivor 原始框）
  vote            纯投票（anchor=b, λ=0）—— 不需要 RGB
  safe_lam{λ}     out = survivor + λ·(V9(b) − survivor)
  safe_lam{λ}+pol 再加逐框回退策略（面积比/中心位移/Δθ/IoU(新,参考)）
用法: python tools/sweep_v9_safe.py --n 300 --device cpu
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, '/data1/wzh26/code_obb')
from obbdata import reader                                  # noqa: E402
from obbdata.canonical import obb_iou_matrix                 # noqa: E402
from hook.bundle import bundle_from_pool                     # noqa: E402
from hook.v9_insert import V9Inserter, SafetyPolicy          # noqa: E402
from hook.v9_knobs import stage1, stage2                     # noqa: E402
from tools.sweep_v9_knobs import ap_subset, best_iou, load_img   # noqa: E402

B = '/data1/wzh26/vectorllm_v3_obb/output'
OURS = f'{B}/std_gzda3test/ours_12e_ep12/predictions.jsonl'
YOLO = f'{B}/std_gzda3test/yolo26n_obb_ep60/predictions.jsonl'
GT = '/data1/wzh26/data/gzda_v3_human_del/annotations/instances_test_rbox.json'


def apply_policy(ref, new, pol=SafetyPolicy()):
    out = new.copy()
    n = len(ref)
    rej = {}
    for i in range(n):
        a, b = ref[i], new[i]
        iou = float(obb_iou_matrix(a.reshape(1, 5), b.reshape(1, 5))[0, 0])
        dth = abs((b[4] - a[4] + math.pi / 2) % math.pi - math.pi / 2)
        drop = math.hypot(b[0] - a[0], b[1] - a[1])
        ar = (b[2] * b[3]) / max(a[2] * a[3], 1e-9)
        scale = math.sqrt(max(a[2] * a[3], 1e-9))
        bad = None
        if not (pol.area_ratio_range[0] <= ar <= pol.area_ratio_range[1]):
            bad = 'area'
        elif drop > pol.max_center_shift_ratio * scale:
            bad = 'shift'
        elif math.degrees(dth) > pol.max_abs_dtheta_deg:
            bad = 'theta'
        elif iou < pol.min_iou_with_ref:
            bad = 'iou'
        if bad:
            out[i] = a
            rej[bad] = rej.get(bad, 0) + 1
    return out, rej


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--thr', type=float, default=0.3)
    ap.add_argument('--nms-iou', type=float, default=0.1)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--out', default='/data1/wzh26/code_obb/work_dirs/probe_v9')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    gt_all, _ = reader.load_gt_as_file_name(GT)
    ours = {it['key']: it for it in reader.load(OURS)['items']}
    yolo = {it['key']: it for it in reader.load(YOLO)['items']}
    names = sorted(set(gt_all) & set(ours) & set(yolo))[:a.n]
    gt_sub = {k: gt_all[k]['rbox'] for k in names}

    ins = V9Inserter(a.seed, device=a.device, fast=False, policy=SafetyPolicy(mode='off'))
    arms = ['baseline', 'vote', 'safe_lam1.0', 'safe_lam0.5', 'safe_lam0.25',
            'safe_lam1.0_pol', 'safe_lam0.5_pol']
    acc = {k: dict(iou=[], dets={}) for k in arms}
    reasons = {}
    t0 = time.time()
    for t, k in enumerate(names):
        rgb = load_img(k)
        H, W = rgb.shape[:2]
        o, y = ours[k], yolo[k]
        pb = np.concatenate([o['rbox'], y['rbox']], 0)
        ps = np.concatenate([o['scores'], y['scores']], 0)
        m = ps >= a.thr
        pb, ps = pb[m], ps[m]
        if not len(pb):
            continue
        g = gt_sub[k]
        bd = bundle_from_pool(pb, ps, np.zeros(len(ps), np.int64), a.nms_iou, frame=(W, H))
        ref, rs, _ = bd.survivors()
        st = stage1(ins, bd, rgb)
        outs = {
            'baseline': ref,
            'vote': stage2(st, lam=0.0),
            'safe_lam1.0': stage2(st, lam=1.0, anchor=ref),
            'safe_lam0.5': stage2(st, lam=0.5, anchor=ref),
            'safe_lam0.25': stage2(st, lam=0.25, anchor=ref),
        }
        p1, r1 = apply_policy(ref, outs['safe_lam1.0']); outs['safe_lam1.0_pol'] = p1
        p2, r2 = apply_policy(ref, outs['safe_lam0.5']); outs['safe_lam0.5_pol'] = p2
        for kk, vv in list(r1.items()) + list(r2.items()):
            reasons[kk] = reasons.get(kk, 0) + vv
        for arm, bx in outs.items():
            acc[arm]['dets'][k] = np.concatenate([bx, rs[:, None]], 1)
            acc[arm]['iou'] += list(best_iou(bx, g))
        if (t + 1) % 50 == 0:
            print('  %d/%d %.0fs' % (t + 1, len(names), time.time() - t0), flush=True)

    base = np.asarray(acc['baseline']['iou'], np.float64)
    rows = []
    for arm in arms:
        x = np.asarray(acc[arm]['iou'], np.float64)
        rows.append(dict(arm=arm, iou_mean=round(float(x.mean()), 4),
                         d_iou=round(float(x.mean() - base.mean()), 4),
                         improved=round(float((x > base + 1e-6).mean()), 3),
                         regressed=round(float((x < base - 1e-6).mean()), 3),
                         ap50=round(ap_subset(gt_sub, acc[arm]['dets'], 0.5), 4),
                         ap75=round(ap_subset(gt_sub, acc[arm]['dets'], 0.75), 4)))
    res = dict(n_images=len(names), n_boxes=int(len(base)), seed=a.seed, thr=a.thr,
               nms_iou=a.nms_iou, reject_reasons=reasons, rows=rows,
               elapsed_sec=round(time.time() - t0, 1))
    outp = os.path.join(a.out, 'safe_curve_seed%d_n%d.json' % (a.seed, a.n))
    json.dump(res, open(outp, 'w'), ensure_ascii=False, indent=1)
    print('\n%-18s %8s %8s %8s %8s %8s %8s' % ('arm', 'iou', 'd_iou', 'impr', 'regr', 'AP50', 'AP75'))
    for r in rows:
        print('%-18s %8.4f %8.4f %8.3f %8.3f %8.4f %8.4f' % (
            r['arm'], r['iou_mean'], r['d_iou'], r['improved'], r['regressed'], r['ap50'], r['ap75']))
    print('rejects', reasons, '->', outp)


if __name__ == '__main__':
    main()
