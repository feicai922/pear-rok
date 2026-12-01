"""跨模型对齐探针：
  1) 多臂预测文件是否同一评测集 / 同顺序 / 同阈值（rank400 与 std）
  2) 我们(le90, w>=h) vs YOLO(θ≈±45°, w,h 不排序) 在同一 tile 上的框匹配：
     规范到 le90 前后的匹配率对比 + Δθ(mod π) 分布 -> 量化"同一物理框不同元组"
用法: python align_probe.py
"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict

import numpy as np
from shapely.geometry import Polygon

B = '/data1/wzh26/vectorllm_v3_obb/output'

ARMS = [
    ('rank400_mix_full12e_ep12', f'{B}/rank400/mix_full12e_ep12'),
    ('rank400_mix_full12e_ep12_lo', f'{B}/rank400/mix_full12e_ep12_lo'),
    ('rank400_mix_bysrc', f'{B}/rank400/mix_bysrc'),
    ('rank400_gzda_only', f'{B}/rank400/gzda_only'),
    ('rank400_gzda_only_scene', f'{B}/rank400/gzda_only_scene'),
    ('rank400_mix30k', f'{B}/rank400/mix30k'),
    ('rank400_yolo26n_obb', f'{B}/rank400/yolo26n_obb'),
    ('rank400_yolo26n_obb_ep60', f'{B}/rank400/yolo26n_obb_ep60'),
]

OURS = f'{B}/std_gzda3test/ours_12e_ep12/predictions.jsonl'
YOLO = f'{B}/std_gzda3test/yolo26n_obb_ep60/predictions.jsonl'


def read_jsonl(path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def box_poly(cx, cy, w, h, t):
    ct, st = math.cos(t), math.sin(t)
    dx, dy = w / 2.0, h / 2.0
    pts = np.array([[-dx, -dy], [dx, -dy], [dx, dy], [-dx, dy]])
    return pts @ np.array([[ct, -st], [st, ct]]).T + np.array([cx, cy])


def wrap_pi2(t):
    """wrap 到 (-pi/2, pi/2]"""
    t = (t + math.pi / 2) % math.pi - math.pi / 2
    if t <= -math.pi / 2 + 1e-12:
        t += math.pi
    return t


def to_le90(w, h, t):
    """把任意等价元组 (w,h,theta) 规范成 le90: w>=h, theta 在 (-pi/2, pi/2]"""
    if w < h:
        w, h = h, w
        t = t + math.pi / 2
    return w, h, wrap_pi2(t)


def iou(P, Q):
    a = P.intersection(Q).area
    u = P.union(Q).area
    return a / u if u > 1e-12 else 0.0


def part1_arms():
    print('\n=== 1) 多臂一致性（rank400） ===')
    ref_names, ref_order = None, None
    rows = []
    for name, d in ARMS:
        p = os.path.join(d, 'predictions.jsonl')
        if not os.path.exists(p):
            print('[miss]', p)
            continue
        recs = read_jsonl(p)
        names = [r['file_name'] for r in recs]
        n_pred = sum(len(r.get('predictions', [])) for r in recs)
        scores = [q['score'] for r in recs for q in r.get('predictions', [])]
        ge03 = sum(1 for s in scores if s >= 0.3)
        if ref_names is None:
            ref_names, ref_order = set(names), names
        s = dict(arm=name, n_rec=len(recs), n_pred=n_pred,
                 boxes_per_img=round(n_pred / max(len(recs), 1), 1),
                 thr03_boxes=ge03,
                 score_min=round(min(scores), 5) if scores else None,
                 same_set=set(names) == ref_names,
                 same_order=names == ref_order,
                 n_common_with_ref=len(set(names) & ref_names))
        summ = os.path.join(d, 'summary.json')
        if os.path.exists(summ):
            sj = json.load(open(summ))
            s['summary_keys'] = sorted(sj.keys())
            s['mAP_50_75'] = sj.get('mAP_50_75')
            s['score_thr'] = sj.get('score_thr')
            s['nms_iou'] = sj.get('nms_iou')
            s['n_anns'] = sj.get('n_anns')
            s['ckpt_tail'] = str(sj.get('ckpt', ''))[-60:]
            s['iou_thrs'] = sj.get('iou_thrs')
        rows.append(s)
        print(json.dumps(s, ensure_ascii=False))
    return rows


def part2_match():
    print('\n=== 2) 同 tile 上 ours vs YOLO 的框匹配（规范到 le90 前后） ===')
    A = {r['file_name']: r['predictions'] for r in read_jsonl(OURS)}
    Bm = {r['file_name']: r['predictions'] for r in read_jsonl(YOLO)}
    common = sorted(set(A) & set(Bm))
    n_match_raw = n_match_canon = n_ours = n_yolo = 0
    dtheta, dtheta_c, swapped = [], [], 0
    matched_iou = []
    for fn in common[:800]:
        pa = [q for q in A[fn] if q['score'] >= 0.3]
        pb = [q for q in Bm[fn] if q['score'] >= 0.3]
        n_ours += len(pa)
        n_yolo += len(pb)
        if not pa or not pb:
            continue
        PA = [Polygon(box_poly(*q['rbox'])) for q in pa]
        # raw: 完全不做规范化
        PB_raw = [Polygon(box_poly(*q['rbox'])) for q in pb]
        # canon: 先把 yolo 的 (w,h,theta) 规范成 le90（几何等价，只是换元组）
        canon = [to_le90(*q['rbox'][2:]) for q in pb]
        PB_canon = [Polygon(box_poly(q['rbox'][0], q['rbox'][1], c[0], c[1], c[2]))
                    for q, c in zip(pb, canon)]

        def greedy(PA_, PB_):
            used, pairs = set(), []
            for i, P in enumerate(PA_):
                bj, bv = -1, 0.0
                for j, Q in enumerate(PB_):
                    if j in used:
                        continue
                    v = iou(P, Q)
                    if v > bv:
                        bj, bv = j, v
                if bv >= 0.5:
                    used.add(bj)
                    pairs.append((i, bj, bv))
            return pairs

        pairs_raw = greedy(PA, PB_raw)
        pairs_canon = greedy(PA, PB_canon)
        n_match_raw += len(pairs_raw)
        n_match_canon += len(pairs_canon)
        for i, j, v in pairs_canon:
            matched_iou.append(v)
            ra, rb = pa[i]['rbox'], pb[j]['rbox']
            d = abs((ra[4] - rb[4]) % math.pi)          # 未规范化的角度差 mod π
            d = min(d, math.pi - d)
            dtheta.append(d)
            dc = abs((ra[4] - canon[j][2]) % math.pi)   # 规范化后的角度差 mod π
            dc = min(dc, math.pi - dc)
            dtheta_c.append(dc)
            if rb[2] < rb[3]:
                swapped += 1
    dtheta = np.asarray(dtheta)
    out = dict(n_tiles=len(common[:800]), ours_boxes=n_ours, yolo_boxes=n_yolo,
               ours_boxes_per_tile=round(n_ours / max(len(common[:800]), 1), 2),
               yolo_boxes_per_tile=round(n_yolo / max(len(common[:800]), 1), 2),
               matched_no_canon=n_match_raw, matched_canon=n_match_canon,
               recall_canon=round(n_match_canon / max(n_ours, 1), 3),
               matched_mean_iou=round(float(np.mean(matched_iou)), 4) if matched_iou else None,
               dtheta_deg=dict(p50=round(float(np.degrees(np.median(dtheta))), 2),
                               p90=round(float(np.degrees(np.percentile(dtheta, 90))), 2),
                               frac_gt_5deg=round(float((np.degrees(dtheta) > 5).mean()), 3)) if len(dtheta) else None,
               frac_yolo_needs_axis_swap=round(swapped / max(len(dtheta), 1), 3),
               dtheta_after_canon_deg=dict(
                   p50=round(float(np.degrees(np.median(dtheta_c))), 2),
                   p90=round(float(np.degrees(np.percentile(dtheta_c, 90))), 2),
                   frac_gt_5deg=round(float((np.degrees(dtheta_c) > 5).mean()), 3)))
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == '__main__':
    r1 = part1_arms()
    r2 = part2_match()
    with open('/data1/wzh26/code_obb/audit/align_report.json', 'w') as f:
        json.dump(dict(arms=r1, match=r2), f, ensure_ascii=False, indent=1)
    print('\n-> audit/align_report.json')
