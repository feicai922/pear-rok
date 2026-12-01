"""V9 零训练插入探针：在我们自己的数据/模型上，量"不训练直接插进去"到底改了什么、稳不稳。

流程（每个 tile）：
  候选池 = ours(Strip-R-CNN) ∪ yolo26n-obb 的 >=thr 框
  bundle = ENR(候选池, nms_iou=0.1)            # 外部重跑同类硬 NMS，得到 keep
  refined = V9Inserter.refine(bundle, rgb)     # 模块本体（GPU/CPU 均可）
对比量（逐 survivor）：
  * IoU(ref, GT_best) vs IoU(new, GT_best)      # oracle 对齐质量，直接看"改好了没有"
  * Δcenter / Δtheta / area_ratio / IoU(new,ref)
  * 子集 AP50 / AP75（改动前后同一批框）
消融：
  * policy off vs strict（回退策略救回多少）
  * identity bundle（无邻框投票）vs pool bundle
  * 错误坐标系（rgb 缩到 512 再喂）——演示 R1 风险是"静默"的

用法: python tools/probe_v9_zeroshot.py --n 60 [--device cpu]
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
from obbdata import reader                                     # noqa: E402
from obbdata.canonical import hbbs, obb_iou_matrix              # noqa: E402
from hook.bundle import bundle_from_pool, bundle_identity       # noqa: E402
from hook.v9_insert import V9Inserter, SafetyPolicy             # noqa: E402

B = '/data1/wzh26/vectorllm_v3_obb/output'
OURS = f'{B}/std_gzda3test/ours_12e_ep12/predictions.jsonl'
YOLO = f'{B}/std_gzda3test/yolo26n_obb_ep60/predictions.jsonl'
GT = '/data1/wzh26/data/gzda_v3_human_del/annotations/instances_test_rbox.json'
IMG = '/data1/wzh26/data/gzda_v3_human_del_jpg/images/test/%s'
EXT = '.jpg'


def load_img(name):
    fn = os.path.splitext(name)[0] + EXT
    return np.asarray(Image.open(IMG % fn).convert('RGB'))


def best_iou_per_box(boxes, gt):
    if len(boxes) == 0:
        return np.zeros(0)
    if len(gt) == 0:
        return np.zeros(len(boxes))
    return obb_iou_matrix(boxes, gt).max(1)


def ap_at(gt_map, det_map, iou_thr):
    """子集 AP（单类、micro、100 点插值）。"""
    n_gt = sum(len(v['rbox']) for v in gt_map.values())
    scs, tps = [], []
    for k, det in det_map.items():
        if len(det) == 0:
            continue
        g = gt_map[k]['rbox']
        if len(g) == 0:
            scs.append(det[:, 5]); tps.append(np.zeros(len(det))); continue
        M = obb_iou_matrix(det[:, :5], g)
        order = np.argsort(-det[:, 5], kind='stable')
        cov = np.zeros(len(g), bool)
        tp = np.zeros(len(det))
        for i in order:
            if M[i].max() >= iou_thr:
                j = int(M[i].argmax())
                if not cov[j]:
                    cov[j] = True
                    tp[i] = 1
        scs.append(det[:, 5]); tps.append(tp)
    if not scs or n_gt == 0:
        return 0.0
    sc = np.concatenate(scs); tp = np.concatenate(tps)
    o = np.argsort(-sc, kind='stable')
    tp = tp[o]
    ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mr = np.concatenate([[0.], rec, [1.]]); mp = np.concatenate([[0.], prec, [0.]])
    for k in range(len(mp) - 2, -1, -1):
        mp[k] = max(mp[k], mp[k + 1])
    idx = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[idx + 1] - mr[idx]) * mp[idx + 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--thr', type=float, default=0.3)
    ap.add_argument('--nms-iou', type=float, default=0.1)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--fast', type=int, default=0)
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--out', default='/data1/wzh26/code_obb/work_dirs/probe_v9')
    a = ap.parse_args()

    gt, _ = reader.load_gt_as_file_name(GT)
    ours = {it['key']: it for it in reader.load(OURS)['items']}
    yolo = {it['key']: it for it in reader.load(YOLO)['items']}
    names = [k for k in sorted(set(gt) & set(ours) & set(yolo))][:a.n]
    os.makedirs(a.out, exist_ok=True)

    ins = V9Inserter(encoder_seed=a.seed, device=a.device, fast=bool(a.fast),
                     policy=SafetyPolicy(), strict_frame=True)
    ins_off = V9Inserter(encoder_seed=a.seed, device=a.device, fast=bool(a.fast),
                         policy=SafetyPolicy(mode='off'), strict_frame=True)

    det_before, det_new, det_off, det_id = {}, {}, {}, {}
    iou_before, iou_new, iou_off, iou_id = [], [], [], []
    audits, t0 = [], time.time()
    n_pool = n_surv = 0
    for t, k in enumerate(names):
        rgb = load_img(k)
        W, H = rgb.shape[1], rgb.shape[0]
        g = gt[k]['rbox']
        bo, by = ours[k], yolo[k]
        pool_b = np.concatenate([bo['rbox'], by['rbox']], 0)
        pool_s = np.concatenate([bo['scores'], by['scores']], 0)
        pool_l = np.zeros(len(pool_s), np.int64)
        m = pool_s >= a.thr
        pool_b, pool_s, pool_l = pool_b[m], pool_s[m], pool_l[m]
        if len(pool_b) == 0:
            continue
        n_pool += len(pool_b)
        bundle = bundle_from_pool(pool_b, pool_s, pool_l, a.nms_iou, frame=(W, H), source='union')
        n_surv += len(bundle)
        ref_b, ref_s, ref_l = bundle.survivors()
        new_b, aud = ins.refine(bundle, rgb)
        off_b, _ = ins_off.refine(bundle, rgb)
        id_bundle = bundle_identity(ref_b, ref_s, ref_l, a.nms_iou, frame=(W, H))
        id_b, _ = ins.refine(id_bundle, rgb)
        audits.append(aud.summary())

        for tag, bx, store in (('before', ref_b, det_before), ('new', new_b, det_new),
                               ('off', off_b, det_off), ('identity', id_b, det_id)):
            d = np.concatenate([bx, ref_s[:, None]], 1)
            store[k] = d
        if len(g):
            iou_before += list(best_iou_per_box(ref_b, g))
            iou_new += list(best_iou_per_box(new_b, g))
            iou_off += list(best_iou_per_box(off_b, g))
            iou_id += list(best_iou_per_box(id_b, g))
        if (t + 1) % 20 == 0:
            print('  %d/%d  %.0fs  pool=%d surv=%d' % (t + 1, len(names), time.time() - t0, n_pool, n_surv),
                  flush=True)

    def st(x):
        x = np.asarray(x, np.float64)
        return dict(n=int(len(x)), mean=round(float(x.mean()), 4), p50=round(float(np.median(x)), 4),
                    p10=round(float(np.percentile(x, 10)), 4), p90=round(float(np.percentile(x, 90)), 4))

    res = dict(
        n_images=len(names), pool_boxes=n_pool, survivors=n_surv, thr=a.thr, nms_iou=a.nms_iou,
        seed=a.seed, device=a.device,
        oracle_iou_before=st(iou_before), oracle_iou_after=st(iou_new),
        oracle_iou_policy_off=st(iou_off), oracle_iou_identity_bundle=st(iou_id),
        frac_improved=round(float(np.mean(np.asarray(iou_new) > np.asarray(iou_before) + 1e-6)), 4),
        frac_regressed=round(float(np.mean(np.asarray(iou_new) < np.asarray(iou_before) - 1e-6)), 4),
        ap50=dict(before=round(ap_at(gt, det_before, 0.5), 4), after=round(ap_at(gt, det_new, 0.5), 4),
                  policy_off=round(ap_at(gt, det_off, 0.5), 4),
                  identity=round(ap_at(gt, det_id, 0.5), 4)),
        ap75=dict(before=round(ap_at(gt, det_before, 0.75), 4), after=round(ap_at(gt, det_new, 0.75), 4),
                  policy_off=round(ap_at(gt, det_off, 0.75), 4),
                  identity=round(ap_at(gt, det_id, 0.75), 4)),
        audits=audits,
    )
    # 汇总审计
    keys = ['n_accept', 'n_reject']
    agg = {k2: int(sum(x[k2] for x in audits)) for k2 in keys}
    reasons = {}
    for x in audits:
        for r, c in x['reject_reasons'].items():
            reasons[r] = reasons.get(r, 0) + c
    agg['reject_reasons'] = reasons
    agg['d_center_px'] = st([x['d_center_px']['p50'] for x in audits if x['d_center_px']])
    agg['d_theta_deg'] = st([x['d_theta_deg']['p50'] for x in audits if x['d_theta_deg']])
    agg['area_ratio'] = st([x['area_ratio']['mean'] for x in audits if x['area_ratio']])
    res['audit_agg'] = agg
    res['elapsed_sec'] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(a.out, 'probe_seed%d.json' % a.seed), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'audits'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
