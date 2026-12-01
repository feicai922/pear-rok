"""V9 零训练插入的旋钮扫描：一次前向，扫 λ / κ / 分量开关 / 证据门控。

输出：每个配置的
  * oracle IoU（逐框与 GT 最佳匹配）均值/中位
  * 相对 baseline 的改善/退化比例
  * 子集 AP50 / AP75（同一批框、同一 GT 子集）
  * λ=0 必须严格等于 baseline（硬断言，验证"可证明不退化"这条路是通的）
用法: python tools/sweep_v9_knobs.py --n 300 --device cpu --seed 101
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, '/data1/wzh26/code_obb')
from obbdata import reader                                   # noqa: E402
from obbdata.canonical import obb_iou_matrix                 # noqa: E402
from hook.bundle import bundle_from_pool                     # noqa: E402
from hook.v9_insert import V9Inserter, SafetyPolicy          # noqa: E402
from hook.v9_knobs import stage1, stage2                     # noqa: E402

B = '/data1/wzh26/vectorllm_v3_obb/output'
OURS = f'{B}/std_gzda3test/ours_12e_ep12/predictions.jsonl'
YOLO = f'{B}/std_gzda3test/yolo26n_obb_ep60/predictions.jsonl'
GT = '/data1/wzh26/data/gzda_v3_human_del/annotations/instances_test_rbox.json'
IMGD = '/data1/wzh26/data/gzda_v3_human_del_jpg/images/test/%s.jpg'


def load_img(name):
    return np.asarray(Image.open(IMGD % os.path.splitext(name)[0]).convert('RGB'))


def best_iou(boxes, gt):
    if len(boxes) == 0 or len(gt) == 0:
        return np.zeros(len(boxes))
    return obb_iou_matrix(boxes, gt).max(1)


def ap_subset(gt_sub, dets, thr):
    n_gt = sum(len(v) for v in gt_sub.values())
    if n_gt == 0:
        return 0.0
    scs, tps = [], []
    for k, det in dets.items():
        g = gt_sub.get(k, np.zeros((0, 5)))
        if len(det) == 0:
            continue
        if len(g) == 0:
            scs.append(det[:, 5]); tps.append(np.zeros(len(det))); continue
        M = obb_iou_matrix(det[:, :5], g)
        order = np.argsort(-det[:, 5], kind='stable')
        cov = np.zeros(len(g), bool); tp = np.zeros(len(det))
        for i in order:
            if M[i].max() >= thr:
                j = int(M[i].argmax())
                if not cov[j]:
                    cov[j] = True; tp[i] = 1
        scs.append(det[:, 5]); tps.append(tp)
    if not scs:
        return 0.0
    sc = np.concatenate(scs); tp = np.concatenate(tps)
    o = np.argsort(-sc, kind='stable'); tp = tp[o]
    ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mr = np.concatenate([[0.], rec, [1.]]); mp = np.concatenate([[0.], prec, [0.]])
    for k in range(len(mp) - 2, -1, -1):
        mp[k] = max(mp[k], mp[k + 1])
    idx = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[idx + 1] - mr[idx]) * mp[idx + 1]))


CONFIGS = []
for lam in (1.0, 0.75, 0.5, 0.25):
    CONFIGS.append(dict(tag='lam%.2f' % lam, lam=lam, kappa=1.0, use_center=True,
                        use_size=True, use_angle=True, gate_tau=None))
CONFIGS += [
    dict(tag='lam1_noangle', lam=1.0, kappa=1.0, use_center=True, use_size=True, use_angle=False, gate_tau=None),
    dict(tag='lam1_sizeonly', lam=1.0, kappa=1.0, use_center=False, use_size=True, use_angle=False, gate_tau=None),
    dict(tag='lam1_centeronly', lam=1.0, kappa=1.0, use_center=True, use_size=False, use_angle=False, gate_tau=None),
    dict(tag='lam1_kappa0.5', lam=1.0, kappa=0.5, use_center=True, use_size=True, use_angle=True, gate_tau=None),
    dict(tag='lam1_gate0.5', lam=1.0, kappa=1.0, use_center=True, use_size=True, use_angle=True, gate_tau=0.5),
    dict(tag='lam1_gate0.7', lam=1.0, kappa=1.0, use_center=True, use_size=True, use_angle=True, gate_tau=0.7),
    dict(tag='lam0.5_gate0.5', lam=0.5, kappa=1.0, use_center=True, use_size=True, use_angle=True, gate_tau=0.5),
]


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

    ins = V9Inserter(encoder_seed=a.seed, device=a.device, fast=False, policy=SafetyPolicy(mode='off'))
    acc = {c['tag']: dict(iou=[], dets={}) for c in CONFIGS}
    base = dict(iou=[], dets={})
    peaks = []
    t0 = time.time()
    nbox = 0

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
        bundle = bundle_from_pool(pb, ps, np.zeros(len(ps), np.int64), a.nms_iou, frame=(W, H))
        ref_b, ref_s, _ = bundle.survivors()
        nbox += len(ref_b)
        base_b = ref_b
        base['dets'][k] = np.concatenate([base_b, ref_s[:, None]], 1)
        base['iou'] += list(best_iou(base_b, gt_sub[k]))

        st = stage1(ins, bundle, rgb)
        peaks += list(st['peak'].numpy()) if st['n'] else []
        for c in CONFIGS:
            out = stage2(st, **{kk: vv for kk, vv in c.items() if kk != 'tag'})
            if len(out) != len(base_b):
                raise SystemExit('输出框数与 survivors 不一致：%d vs %d' % (len(out), len(base_b)))
            if c['tag'] == 'lam0.00' or (c['lam'] == 0.0):
                assert np.abs(out - base_b).max() < 1e-9, 'λ=0 不等于 baseline'
            acc[c['tag']]['dets'][k] = np.concatenate([out, ref_s[:, None]], 1)
            acc[c['tag']]['iou'] += list(best_iou(out, gt_sub[k]))
        if (t + 1) % 50 == 0:
            print('  %d/%d %.0fs boxes=%d' % (t + 1, len(names), time.time() - t0, nbox), flush=True)

    def rep(iou):
        x = np.asarray(iou, np.float64)
        bb = np.asarray(base['iou'], np.float64)
        return dict(n=int(len(x)), mean=round(float(x.mean()), 4), p50=round(float(np.median(x)), 4),
                    d_mean=round(float(x.mean() - bb.mean()), 4),
                    improved=round(float((x > bb + 1e-6).mean()), 3),
                    regressed=round(float((x < bb - 1e-6).mean()), 3))

    rows = [dict(tag='baseline', iou=rep(base['iou']),
                 ap50=round(ap_subset(gt_sub, base['dets'], 0.5), 4),
                 ap75=round(ap_subset(gt_sub, base['dets'], 0.75), 4))]
    for c in CONFIGS:
        d = acc[c['tag']]
        rows.append(dict(tag=c['tag'], iou=rep(d['iou']),
                         ap50=round(ap_subset(gt_sub, d['dets'], 0.5), 4),
                         ap75=round(ap_subset(gt_sub, d['dets'], 0.75), 4)))
    pk = np.asarray(peaks)
    res = dict(n_images=len(names), n_boxes=nbox, seed=a.seed, thr=a.thr, nms_iou=a.nms_iou,
               peak_stats=dict(p10=round(float(np.percentile(pk, 10)), 4),
                               p50=round(float(np.median(pk)), 4),
                               p90=round(float(np.percentile(pk, 90)), 4)) if len(pk) else None,
               rows=rows, elapsed_sec=round(time.time() - t0, 1))
    outp = os.path.join(a.out, 'sweep_seed%d_n%d.json' % (a.seed, a.n))
    json.dump(res, open(outp, 'w'), ensure_ascii=False, indent=1)
    print('\n%-18s %8s %8s %8s %8s %8s %8s' % ('config', 'iou_mean', 'd_mean', 'impr', 'regr', 'AP50', 'AP75'))
    for r in rows:
        print('%-18s %8.4f %8.4f %8.3f %8.3f %8.4f %8.4f' % (
            r['tag'], r['iou']['mean'], r['iou']['d_mean'],
            r['iou']['improved'], r['iou']['regressed'], r['ap50'], r['ap75']))
    print('\npeak stats', res['peak_stats'], 'elapsed', res['elapsed_sec'], 's ->', outp)


if __name__ == '__main__':
    main()
