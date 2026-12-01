"""跨模型闭环实验：投票策略在 NMS-free 宿主（YOLO26n-OBB）上成不成立。

两个场景（避免"多框收益"污染结论）：
  A 大池：候选池 = 模型 score>=0.01 全量；ENR(0.1) → survivors（框数多于宿主，AP 天然更高）
  B 等阈值：候选池 = 模型 score>=0.3（=宿主自己的输出阈值）；ENR(0.1) → survivors（只做去重）
每个场景都比 identity / vote / lam*，并落盘 npz 供 hook/calibrate.py 做配对 bootstrap。

用法: python tools/host_yolo_vote.py --n 400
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
from obbdata import reader                                        # noqa: E402
from obbdata.writer import write_canonical_npz                     # noqa: E402
from hook.adapters import enr_from_ultralytics                     # noqa: E402
from hook.v9_insert import V9Inserter, SafetyPolicy                # noqa: E402
from hook.v9_knobs import stage1, stage2                           # noqa: E402
from eval.simple_ap import ap_at, best_iou                         # noqa: E402

B = '/data1/wzh26/vectorllm_v3_obb/output'
PRED = f'{B}/std_gzda3test/yolo26n_obb_ep60/predictions.jsonl'
GT = '/data1/wzh26/data/gzda_v3_human_del/annotations/instances_test_rbox.json'
IMGD = '/data1/wzh26/data/gzda_v3_human_del_jpg/images/test/%s.jpg'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--thr', type=float, default=0.3)
    ap.add_argument('--group-iou', type=float, default=0.1)
    ap.add_argument('--lams', default='0.25,1.0')
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--out', default='/data1/wzh26/code_obb/work_dirs/host_yolo_vote')
    a = ap.parse_args()
    lams = [float(x) for x in a.lams.split(',')]
    os.makedirs(a.out, exist_ok=True)
    dirA = os.path.join(a.out, 'A_pool001'); dirB = os.path.join(a.out, 'B_pool030')
    os.makedirs(dirA, exist_ok=True); os.makedirs(dirB, exist_ok=True)

    gt, _ = reader.load_gt_as_file_name(GT)
    by = {it['key']: it for it in reader.load(PRED)['items']}
    names = sorted(set(gt) & set(by))[:a.n]
    ins = V9Inserter(a.seed, device='cpu', fast=False, policy=SafetyPolicy(mode='off'))

    arms = {}   # (scenario, arm) -> {key: (N,6)}
    def add(sc, arm, k, boxes, scores):
        arms.setdefault((sc, arm), {})[k] = np.concatenate(
            [np.asarray(boxes, np.float64).reshape(-1, 5), np.asarray(scores, np.float64)[:, None]], 1)

    t0 = time.time()
    for i, k in enumerate(names):
        it = by[k]
        rgb = np.asarray(Image.open(IMGD % os.path.splitext(k)[0]).convert('RGB'))
        H, W = rgb.shape[:2]
        d7 = np.concatenate([it['rbox'], it['scores'][:, None], np.zeros((len(it['scores']), 1))], 1)
        host = d7[d7[:, 5] >= a.thr]
        add('host', 'host_as_is', k, host[:, :5], host[:, 5])
        for sc, pool_thr in (('A', 0.01), ('B', a.thr)):
            bd = enr_from_ultralytics(d7, frame=(W, H), group_iou=a.group_iou, score_thr=pool_thr)
            sb, ss, _ = bd.survivors()
            add(sc, 'identity', k, sb, ss)
            if len(sb) == 0:
                continue
            st = stage1(ins, bd, rgb)
            add(sc, 'vote', k, stage2(st, lam=0.0), ss)
            for l in lams:
                add(sc, 'lam%.2f' % l, k, stage2(st, lam=l, anchor=sb), ss)
        if (i + 1) % 100 == 0:
            print('  %d/%d %.0fs' % (i + 1, len(names), time.time() - t0), flush=True)

    gt_sub = {k: gt[k]['rbox'] for k in names}
    rows = []
    for (sc, arm), dets in sorted(arms.items()):
        d = dict(sc=sc, arm=arm, n=len(dets),
                 boxes=int(sum(len(v) for v in dets.values())),
                 ap50=round(ap_at(gt_sub, dets, 0.5), 4), ap75=round(ap_at(gt_sub, dets, 0.75), 4))
        rows.append(d)
        if sc in ('A', 'B'):
            outdir = dirA if sc == 'A' else dirB
            items = [(k, k, v[:, :5], v[:, 5], np.zeros(len(v), np.int64), (1024, 1024))
                     for k, v in dets.items()]
            write_canonical_npz(os.path.join(outdir, 'arm_%s.npz' % arm), items)
    res = dict(n_images=len(names), thr=a.thr, group_iou=a.group_iou, seed=a.seed, rows=rows,
               elapsed_sec=round(time.time() - t0, 1))
    json.dump(res, open(os.path.join(a.out, 'summary.json'), 'w'), ensure_ascii=False, indent=1)

    print('\n%-4s %-10s %6s %7s %8s %8s' % ('sc', 'arm', 'n', 'boxes', 'AP50', 'AP75'))
    for r in rows:
        print('%-4s %-10s %6d %7d %8.4f %8.4f' % (r['sc'], r['arm'], r['n'], r['boxes'], r['ap50'], r['ap75']))
    print('\n-> %s' % a.out)


if __name__ == '__main__':
    main()
