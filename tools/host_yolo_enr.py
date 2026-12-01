"""第二个真实宿主：YOLO26n-OBB（ultralytics 8.4.40，end2end 无 NMS）。

该宿主没有 NMS，所以用 ENR（外部 NMS 重建）造出"原生最终 NMS 记录"：
  候选池 = 模型自己的全量预测（score >= pool_thr，默认 0.01）
  keep   = 在候选池上重跑同类硬 NMS（group_iou=0.1）
两个 baseline：
  host_as_is  = 模型原样输出（score >= 0.3，不做 NMS）—— 现成 jsonl 的评法
  enr_base    = ENR survivors（插入后的公平对照）
用法: python tools/host_yolo_enr.py --n 400
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, '/data1/wzh26/code_obb')
from obbdata import reader                                       # noqa: E402
from obbdata.canonical import obb_iou_matrix, to_canonical        # noqa: E402
from hook.adapters import enr_from_ultralytics                    # noqa: E402
from hook.v9_insert import V9Inserter, SafetyPolicy               # noqa: E402
from hook.v9_knobs import stage1, stage2                          # noqa: E402
from eval.simple_ap import ap_at as _ap, best_iou as _best         # noqa: E402

B = '/data1/wzh26/vectorllm_v3_obb/output'
PRED = f'{B}/std_gzda3test/yolo26n_obb_ep60/predictions.jsonl'
GT = '/data1/wzh26/data/gzda_v3_human_del/annotations/instances_test_rbox.json'
IMGD = '/data1/wzh26/data/gzda_v3_human_del_jpg/images/test/%s.jpg'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--pool-thr', type=float, default=0.01)
    ap.add_argument('--thr', type=float, default=0.3, help='宿主输出阈值（评 AP 用）')
    ap.add_argument('--group-iou', type=float, default=0.1)
    ap.add_argument('--lams', default='0.25,0.5,1.0')
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--out', default='/data1/wzh26/code_obb/work_dirs/host_yolo')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    gt, _ = reader.load_gt_as_file_name(GT)
    ds = reader.load(PRED)
    by = {it['key']: it for it in ds['items']}
    names = [k for k in sorted(set(gt) & set(by))][:a.n]
    lams = [float(x) for x in a.lams.split(',')]
    arms = {k: dict(dets={}, iou=[]) for k in
            ['host_as_is', 'enr_base', 'enr_at_thr', 'vote'] + ['lam%.2f' % l for l in lams]}
    ins = V9Inserter(a.seed, device='cpu', fast=False, policy=SafetyPolicy(mode='off'))
    t0 = time.time()
    n_cand = n_keep = 0
    for i, k in enumerate(names):
        it = by[k]
        rgb = np.asarray(Image.open(IMGD % os.path.splitext(k)[0]).convert('RGB'))
        H, W = rgb.shape[:2]
        d7 = np.concatenate([it['rbox'], it['scores'][:, None],
                             np.zeros((len(it['scores']), 1))], 1)     # (N,7) 单类
        g = gt[k]['rbox']

        host = d7[d7[:, 5] >= a.thr]
        arms['host_as_is']['dets'][k] = host[:, [0, 1, 2, 3, 4, 5]]
        arms['host_as_is']['iou'] += list(_best(host[:, :5], g))

        bd = enr_from_ultralytics(d7, frame=(W, H), group_iou=a.group_iou, score_thr=a.pool_thr)
        n_cand += len(bd.boxes); n_keep += len(bd.keep)
        sb, ss, _ = bd.survivors()
        arms['enr_base']['dets'][k] = np.concatenate([sb, ss[:, None]], 1)
        arms['enr_base']['iou'] += list(_best(sb, g))
        # 等阈值对照：ENR 之后再用宿主同样的 0.3 过滤，把"去重收益"与"多框收益"分开
        m3 = ss >= a.thr
        arms['enr_at_thr']['dets'][k] = np.concatenate([sb[m3], ss[m3, None]], 1)
        arms['enr_at_thr']['iou'] += list(_best(sb[m3], g))
        if len(sb) == 0:
            continue
        st = stage1(ins, bd, rgb)
        vb = stage2(st, lam=0.0)
        arms['vote']['dets'][k] = np.concatenate([vb, ss[:, None]], 1)
        arms['vote']['iou'] += list(_best(vb, g))
        for l in lams:
            bx = stage2(st, lam=l, anchor=sb)
            arms['lam%.2f' % l]['dets'][k] = np.concatenate([bx, ss[:, None]], 1)
            arms['lam%.2f' % l]['iou'] += list(_best(bx, g))
        if (i + 1) % 100 == 0:
            print('  %d/%d %.0fs' % (i + 1, len(names), time.time() - t0), flush=True)

    gt_sub = {k: gt[k]['rbox'] for k in arms['enr_base']['dets']}
    base = np.asarray(arms['enr_base']['iou'], np.float64)
    rows = []
    for tag, d in arms.items():
        if not d['dets']:
            continue
        x = np.asarray(d['iou'], np.float64)
        rows.append(dict(arm=tag, n=len(x), iou_mean=round(float(x.mean()), 4),
                         d_vs_enr=round(float(x.mean() - base.mean()), 4),
                         ap50=round(_ap(gt_sub, d['dets'], 0.5), 4),
                         ap75=round(_ap(gt_sub, d['dets'], 0.75), 4)))
    res = dict(n_images=len(names), pool_thr=a.pool_thr, score_thr=a.thr, group_iou=a.group_iou,
               seed=a.seed, cand_per_tile=round(n_cand / max(len(names), 1), 1),
               keep_per_tile=round(n_keep / max(len(names), 1), 1),
               elapsed_sec=round(time.time() - t0, 1), rows=rows)
    json.dump(res, open(os.path.join(a.out, 'e2e.json'), 'w'), ensure_ascii=False, indent=1)
    print('\n%-12s %6s %8s %9s %8s %8s' % ('arm', 'n', 'iou', 'd_vs_enr', 'AP50', 'AP75'))
    for r in rows:
        print('%-12s %6d %8.4f %9.4f %8.4f %8.4f' % (r['arm'], r['n'], r['iou_mean'],
                                                     r['d_vs_enr'], r['ap50'], r['ap75']))
    print('\n候选/tile %.1f  keep/tile %.1f  -> %s' % (res['cand_per_tile'], res['keep_per_tile'],
                                                       os.path.join(a.out, 'e2e.json')))


if __name__ == '__main__':
    main()
