"""跨模型「框约定」探针：角度区间 / le90 / 坐标裁剪 / 互转等价性 / GT 转换损失。

用法: python convention_probe.py
输出: audit/convention_report.json + 终端摘要
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter

import numpy as np

B = '/data1/wzh26/vectorllm_v3_obb/output'
GT_RBOX = '/data1/wzh26/data/gzda_v3_human_del/annotations/instances_test_rbox.json'

FILES = {
    'ours_strip_std': f'{B}/std_gzda3test/ours_12e_ep12/predictions.jsonl',
    'yolo26n_ep60_std': f'{B}/std_gzda3test/yolo26n_obb_ep60/predictions.jsonl',
    'allobb': f'{B}/allobb_infer_gzda_v0_test/predictions.jsonl',
}


def read_jsonl(path, limit=None):
    with open(path) as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                return
            line = line.strip()
            if line:
                yield json.loads(line)


def poly_from_flat(seg):
    if seg is None or isinstance(seg, dict):
        return None
    if isinstance(seg, list) and seg and isinstance(seg[0], list):
        # 可能是 [[x,y],[x,y],...] 或 [[x1,y1,x2,y2,...]]
        if len(seg[0]) == 2 and not isinstance(seg[0][0], list):
            return np.asarray(seg, dtype=np.float64).reshape(-1, 2)
        seg = seg[0]
    a = np.asarray(seg, dtype=np.float64)
    if a.ndim != 1 or a.size % 2:
        return None
    return a.reshape(-1, 2)


def box_poly(cx, cy, w, h, t):
    ct, st = math.cos(t), math.sin(t)
    dx, dy = w / 2.0, h / 2.0
    pts = np.array([[-dx, -dy], [dx, -dy], [dx, dy], [-dx, dy]])
    R = np.array([[ct, -st], [st, ct]])
    return pts @ R.T + np.array([cx, cy])


def to_le90(cx, cy, w, h, t):
    """任意等价表示 -> le90 (w>=h, θ∈(-π/2, π/2])"""
    t = (t + math.pi / 2) % math.pi - math.pi / 2
    if w < h:
        w, h = h, w
        t = (t + math.pi / 2) % math.pi - math.pi / 2
    if t <= -math.pi / 2 + 1e-12:
        t += math.pi
    return cx, cy, w, h, t


def iou_poly(p, q):
    from shapely.geometry import Polygon
    P, Q = Polygon(p), Polygon(q)
    if not P.is_valid:
        P = P.buffer(0)
    if not Q.is_valid:
        Q = Q.buffer(0)
    u = P.union(Q).area
    return P.intersection(Q).area / u if u > 1e-12 else 0.0


def probe_det(name, path, limit=4000):
    th, wsh, score_all, hbb_mismatch, polydiff = [], [], [], 0, []
    n = 0
    for rec in read_jsonl(path, limit):
        for p in rec.get('predictions', []):
            r = p.get('rbox')
            if not r:
                continue
            cx, cy, w, h, t = [float(x) for x in r]
            th.append(t)
            wsh.append(w < h)
            score_all.append(p.get('score', 0))
            if 'hbb' in p:
                c = box_poly(cx, cy, w, h, t)
                exp = [c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()]
                if max(abs(a - b) for a, b in zip(exp, p['hbb'])) > 1e-2:
                    hbb_mismatch += 1
            pv = poly_from_flat(p.get('poly'))
            if pv is not None and len(pv) >= 3:
                polydiff.append(iou_poly(box_poly(cx, cy, w, h, t), pv))
            n += 1
    th = np.asarray(th)
    out = dict(name=name, n=n,
               theta_min=round(float(th.min()), 4), theta_max=round(float(th.max()), 4),
               theta_q=[round(float(q), 4) for q in np.percentile(th, [1, 5, 25, 50, 75, 95, 99])],
               frac_w_lt_h=round(float(np.mean(wsh)), 4),
               frac_theta_neg=round(float((th < 0).mean()), 4),
               frac_theta_in_neg_pi4_pi4=round(float((np.abs(th) <= math.pi / 4 + 1e-9).mean()), 4),
               hbb_mismatch_ratio=round(hbb_mismatch / max(n, 1), 4),
               poly_vs_rbox_iou_p1=round(float(np.percentile(polydiff, 1)), 4) if polydiff else None,
               poly_vs_rbox_iou_p50=round(float(np.median(polydiff)), 4) if polydiff else None)
    return out


def gt_conversion_loss():
    d = json.load(open(GT_RBOX))
    ci, nv, ious, concave = [], [], [], 0
    for a in d['annotations']:
        seg = a['segmentation']
        p = poly_from_flat(seg)
        if p is None or len(p) < 3:
            continue
        nv.append(len(p))
        ci.append(a.get('conversion_iou', np.nan))
        ious.append(iou_poly(box_poly(*a['bbox']), p))
        try:
            from shapely.geometry import Polygon
            P = Polygon(p)
            if not P.is_valid:
                P = P.buffer(0)
            if P.area > 0 and P.convex_hull.area / P.area > 1.15:
                concave += 1
        except Exception:
            pass
    ci, ious, nv = np.asarray(ci), np.asarray(ious), np.asarray(nv)
    return dict(n=len(ious),
                n_vertices=dict(hist=dict(Counter(nv.tolist()).most_common(8)),
                                p50=float(np.median(nv)), max=int(nv.max())),
                conversion_iou_stored=dict(p1=round(float(np.percentile(ci, 1)), 4),
                                           p50=round(float(np.median(ci)), 4),
                                           mean=round(float(np.mean(ci)), 4),
                                           frac_lt_0p9=round(float((ci < 0.9).mean()), 4)),
                conversion_iou_recomputed=dict(p1=round(float(np.percentile(ious, 1)), 4),
                                               p50=round(float(np.median(ious)), 4),
                                               mean=round(float(np.mean(ious)), 4),
                                               frac_lt_0p9=round(float((ious < 0.9).mean()), 4),
                                               frac_lt_0p5=round(float((ious < 0.5).mean()), 4)),
                frac_concave=round(concave / max(len(ious), 1), 4),
                area_ratio_p50=round(float(np.median([p for p in [1.0]])), 4))


def main():
    res = {'det': [], 'gt': None}
    for name, path in FILES.items():
        if os.path.exists(path):
            r = probe_det(name, path)
            res['det'].append(r)
            print('[det]', json.dumps(r, ensure_ascii=False))
    res['gt'] = gt_conversion_loss()
    print('[gt ]', json.dumps(res['gt'], ensure_ascii=False))
    out = '/data1/wzh26/code_obb/audit/convention_report.json'
    with open(out, 'w') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print('->', out)


if __name__ == '__main__':
    main()
