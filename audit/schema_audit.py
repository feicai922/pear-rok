"""OBB/检测跨模型 JSON 一致性审计。

对每个预测文件：
  * 识别容器类型 / 顶层键 / 记录键 / 框字段键
  * 统计框字段的几何约定：角度单位（rad/deg）、le90（w>=h）、poly 与 rbox 是否自洽、
    hbb 是否为 rbox 外接框、坐标范围与越界、NaN/Inf、退化框
  * 统计 score 分布 -> 反推有效阈值
  * 识别 join key（image_id / file_name / image 路径）
  * 与 GT 的图片集合做对齐（可选，由 --gt 指定）

用法:
  python schema_audit.py --out audit/schema_report.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter

import numpy as np

GT_V3 = '/data1/wzh26/data/gzda_v3_human_del/annotations/instances_test.json'

B = '/data1/wzh26/vectorllm_v3_obb/output'
TARGETS = [
    # ---- tile 级统一推理 jsonl（单阶段 / 两阶段）----
    ('det_jsonl_ours_striprcnn_v0test', f'{B}/infer_gzda_12e_ep12_full/predictions.jsonl'),
    ('det_jsonl_yolo26n_obb_v0test', f'{B}/infer_gzda_yolo26n_obb/predictions.jsonl'),
    ('det_jsonl_yolo26n_obb_ep60_v0test', f'{B}/infer_gzda_yolo26n_obb_ep60/predictions.jsonl'),
    ('det_jsonl_std_ours_v3test', f'{B}/std_gzda3test/ours_12e_ep12/predictions.jsonl'),
    ('det_jsonl_std_yolo_v3test', f'{B}/std_gzda3test/yolo26n_obb_ep60/predictions.jsonl'),
    ('det_jsonl_allobb_v0test', f'{B}/allobb_infer_gzda_v0_test/predictions.jsonl'),
    # ---- rank400 多模型臂 ----
    ('rank400_mix_full12e_ep12', f'{B}/rank400/mix_full12e_ep12/predictions.jsonl'),
    ('rank400_mix_full12e_ep12_lo', f'{B}/rank400/mix_full12e_ep12_lo/predictions.jsonl'),
    ('rank400_mix_bysrc', f'{B}/rank400/mix_bysrc/predictions.jsonl'),
    ('rank400_gzda_only', f'{B}/rank400/gzda_only/predictions.jsonl'),
    ('rank400_gzda_only_scene', f'{B}/rank400/gzda_only_scene/predictions.jsonl'),
    ('rank400_mix30k', f'{B}/rank400/mix30k/predictions.jsonl'),
    ('rank400_yolo26n_obb', f'{B}/rank400/yolo26n_obb/predictions.jsonl'),
    ('rank400_yolo26n_obb_ep60', f'{B}/rank400/yolo26n_obb_ep60/predictions.jsonl'),
    # ---- mmrotate 原生 test 输出（另一个格式）----
    ('mmrotate_detections_strip', '/data1/wzh26/code/Strip-R-CNN/work_dirs/gzda_strip_s/test_67716/detections.jsonl'),
    # ---- 大图级（整景）输出 ----
    ('bigimg_pipe_shard3', f'{B}/allobb_pipe_big/shard3/urban_tongrenshi-5.json'),
    ('bigimg_vl', f'{B}/allobb_vl_big/urban_tongrenshi-5.json'),
    ('bigimg_vl_hbb', f'{B}/allobb_vl_big_official_hbb/urban_tongrenshi-5.json'),
    ('bigimg_yolo_detect_speedup', '/data1/wzh26/code/detect-speedup/output/yolo_test/json/rural_anshunshi-4.json'),
    ('bigimg_vectorllm_polys', '/data1/wzh26/code/detect-speedup/output/pre1023_vectorllm/polygons.jsonl'),
    # ---- COCO results ----
    ('coco_p3_scnet_segm', '/data1/wzh26/runs/gzda_v0_test_infer/p3_scnet-r101.segm.json'),
    ('coco_p3_scnet_bbox', '/data1/wzh26/runs/gzda_v0_test_infer/p3_scnet-r101.bbox.json'),
    ('coco_yolo_preds', '/data1/wzh26/runs/gzda_v0_test_infer/yolo26n-seg/predictions.json'),
    ('coco_p2pformer_gzda_v3', '/data1/wzh26/data/gzda_v3_eval/p2pformer_segm.json'),
    # ---- GT ----
    ('gt_v3_test_poly', GT_V3),
    ('gt_v3_test_rbox', '/data1/wzh26/data/gzda_v3_human_del/annotations/instances_test_rbox.json'),
    ('gt_rank400', f'{B}/rank400/ann400.json'),
]

BOX_KEYS = ('rbox', 'rbox_xywha_rad', 'rbox_xywha', 'bbox', 'box', 'hbb', 'aabb',
            'poly', 'polygon', 'polygon_xy', 'segmentation', 'boxes')
SCORE_KEYS = ('score', 'scores', 'confidence', 'conf')
ID_KEYS = ('file_name', 'image', 'image_id', 'id', 'name')


def flatten_preds(obj):
    """把任意格式的记录展开成 (id_key, id_val, list_of_box_dicts)。"""
    if not isinstance(obj, dict):
        return None
    idk = next((k for k in ID_KEYS if k in obj), None)
    idv = obj.get(idk) if idk else None
    for k in ('predictions', 'detections', 'boxes', 'annotations'):
        if k in obj and isinstance(obj[k], list):
            return idk, idv, obj[k], k
    # 本身就是一条框字典
    return idk, idv, [obj], None


def box_poly(rbox):
    """(cx,cy,w,h,theta) -> 4x2 角点（theta 为 rad）。"""
    cx, cy, w, h, t = [float(v) for v in rbox]
    ct, st = math.cos(t), math.sin(t)
    dx, dy = w / 2.0, h / 2.0
    pts = np.array([[-dx, -dy], [dx, -dy], [dx, dy], [-dx, dy]], dtype=np.float64)
    R = np.array([[ct, -st], [st, ct]])
    return pts @ R.T + np.array([cx, cy])


def poly_from_flat(seg):
    """COCO 多边形: [[x1,y1,x2,y2,...]] 或 [x1,y1,...] -> Nx2"""
    if isinstance(seg, dict):
        return None
    if isinstance(seg, list) and seg and isinstance(seg[0], list):
        seg = seg[0]
    a = np.asarray(seg, dtype=np.float64)
    if a.ndim != 1 or a.size % 2:
        return None
    return a.reshape(-1, 2)


def robust_poly_iou(p, q):
    """两个 Nx2 多边形的 IoU（用 shapely，多边形顶点数可不同）。"""
    try:
        from shapely.geometry import Polygon
        P, Q = Polygon(p), Polygon(q)
        if not P.is_valid:
            P = P.buffer(0)
        if not Q.is_valid:
            Q = Q.buffer(0)
        u = P.union(Q).area
        return (P.intersection(Q).area / u) if u > 1e-12 else 0.0
    except Exception:
        return None


def analyse(name, path, gt_images=None, max_records=4000):
    if not os.path.exists(path):
        return {'name': name, 'path': path, 'error': 'missing'}
    res = {'name': name, 'path': path, 'size_mb': round(os.path.getsize(path) / 1e6, 2)}
    try:
        if path.endswith('.jsonl'):
            recs = []
            with open(path) as f:
                for i, line in enumerate(f):
                    if i >= max_records:
                        break
                    line = line.strip()
                    if line:
                        recs.append(json.loads(line))
                n_total = i + 1 if recs else 0
            res['container'] = 'jsonl'
            res['n_records_sampled'] = len(recs)
            res['n_records_with_preds'] = len(recs)
            top_type = 'record_stream'
        else:
            with open(path) as f:
                obj = json.load(f)
            res['container'] = 'json'
            if isinstance(obj, list):
                top_type = 'list'
                res['top_keys'] = None
                recs = obj[:max_records]
                res['n_records_sampled'] = len(recs)
            elif isinstance(obj, dict):
                res['top_keys'] = list(obj.keys())
                if 'images' in obj and 'annotations' in obj:
                    top_type = 'coco_gt'
                    recs = obj['annotations'][:max_records]
                    res['n_records_sampled'] = len(recs)
                    res['n_images'] = len(obj['images'])
                    res['n_annotations'] = len(obj['annotations'])
                    res['categories'] = obj.get('categories')
                    res['info'] = obj.get('info')
                    res['images_sample'] = obj['images'][:2]
                elif 'detections' in obj:
                    top_type = 'bigimage_scene'
                    recs = obj['detections'][:max_records]
                    res['n_records_sampled'] = len(recs)
                    res['scene_meta'] = {k: v for k, v in obj.items()
                                         if k not in ('detections', 'no_cls', 'with_cls', 'preds',
                                                      'predictions', 'timing')}
                else:
                    top_type = 'dict_other'
                    recs = []
                    res['n_records_sampled'] = 0
            else:
                return dict(res, error='unknown top type %s' % type(obj).__name__)
        res['top_type'] = top_type
        res['n_records_total'] = res.get('n_records_total', len(recs))

        # ---------- 键统计 ----------
        rec_key_c, box_key_c, id_key_c, score_key_c = Counter(), Counter(), Counter(), Counter()
        n_pred = 0
        ids = []
        ids_sorted_flag = True
        prev = None
        for r in recs:
            rec_key_c.update(r.keys() if isinstance(r, dict) else [])
            got = flatten_preds(r)
            if got:
                idk, idv, plist, container = got
                id_key_c[idk] += 1
                if idv is not None:
                    ids.append(idv)
                    if prev is not None and isinstance(idv, str) and isinstance(prev, str) and idv < prev:
                        ids_sorted_flag = False
                    prev = idv
                for p in plist:
                    if not isinstance(p, dict):
                        continue
                    n_pred += 1
                    box_key_c.update(p.keys())
                    for sk in SCORE_KEYS:
                        if sk in p:
                            score_key_c[sk] += 1
                            break
        res['record_keys'] = dict(rec_key_c.most_common())
        res['box_keys'] = dict(box_key_c.most_common())
        res['id_keys'] = dict(id_key_c.most_common())
        res['score_keys'] = dict(score_key_c.most_common())
        res['n_preds_sampled'] = n_pred
        res['ids_lexicographically_sorted'] = ids_sorted_flag
        res['n_dup_ids'] = len(ids) - len(set(map(str, ids)))

        # ---------- 数值统计 ----------
        scores, angles, whs, bounds = [], [], [], []
        n_le90_ok = n_le90_tot = 0
        nan_cnt = deg_cnt = neg_wh = 0
        poly_iou, hbb_ok, hbb_tot = [], 0, 0
        decimals = 0
        for r in recs:
            got = flatten_preds(r)
            if not got:
                continue
            for p in got[2]:
                if not isinstance(p, dict):
                    continue
                for sk in SCORE_KEYS:
                    if sk in p and isinstance(p[sk], (int, float)):
                        scores.append(float(p[sk]))
                        s = repr(p[sk])
                        if '.' in s:
                            decimals = max(decimals, len(s.split('.')[1]))
                        break
                rbox = None
                for bk in ('rbox', 'rbox_xywha_rad', 'rbox_xywha', 'bbox'):
                    v = p.get(bk)
                    if isinstance(v, list) and len(v) in (5, 8):
                        if len(v) == 5:
                            rbox = [float(x) for x in v]
                        break
                if rbox is not None:
                    cx, cy, w, h, t = rbox
                    if not all(map(math.isfinite, rbox)):
                        nan_cnt += 1
                        continue
                    angles.append(t)
                    whs.append((w, h))
                    if w <= 0 or h <= 0:
                        neg_wh += 1
                    n_le90_tot += 1
                    n_le90_ok += int(w >= h)
                    bounds.append((cx, cy))
                    # poly 自洽性
                    pv = p.get('poly') or p.get('polygon') or p.get('polygon_xy') or p.get('segmentation')
                    if pv is not None:
                        pp = poly_from_flat(pv)
                        if pp is not None and len(pp) >= 3:
                            iou = robust_poly_iou(box_poly(rbox), pp)
                            if iou is not None:
                                poly_iou.append(iou)
                    # hbb 自洽性
                    hv = p.get('hbb') or p.get('aabb')
                    if isinstance(hv, list) and len(hv) == 4:
                        c = box_poly(rbox)
                        exp = [c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()]
                        hbb_tot += 1
                        if max(abs(a - b) for a, b in zip(exp, hv)) < 1e-2:
                            hbb_ok += 1
                elif isinstance(p.get('segmentation'), (list, dict)) or isinstance(p.get('poly'), list):
                    pv = p.get('poly') or p.get('polygon') or p.get('segmentation')
                    pp = poly_from_flat(pv)
                    if pp is not None and len(pp) >= 3 and np.isfinite(pp).all():
                        bounds.append((pp[:, 0].mean(), pp[:, 1].mean()))

        def stat(a):
            if not a:
                return None
            a = np.asarray(a, dtype=np.float64)
            return dict(min=float(a.min()), p50=float(np.median(a)), mean=float(a.mean()),
                        max=float(a.max()), n=int(a.size))

        res['scores'] = stat(scores)
        if scores:
            s = np.asarray(scores)
            for thr in (0.5, 0.3, 0.25, 0.1, 0.05, 0.01, 0.001):
                res['n_ge_%g' % thr] = int((s >= thr).sum())
        res['score_decimals_max'] = decimals
        res['angles'] = stat(angles)
        if angles:
            ma = max(abs(x) for x in angles)
            res['angle_unit_guess'] = 'deg' if ma > 1.65 else 'rad'
            res['angle_abs_max'] = round(ma, 4)
            res['angle_abs_gt_pi_2'] = int(sum(1 for x in angles if abs(x) > math.pi / 2 + 1e-6))
        if whs:
            w = np.asarray([a for a, _ in whs])
            h = np.asarray([b for _, b in whs])
            res['w_over_h_p50'] = round(float(np.median(w / np.maximum(h, 1e-9))), 3)
            res['le90_ratio_w_ge_h'] = round(n_le90_ok / max(n_le90_tot, 1), 4)
            res['neg_wh_count'] = neg_wh
        res['nan_count'] = nan_cnt
        res['n_poly_checked'] = len(poly_iou)
        if poly_iou:
            pi = np.asarray(poly_iou)
            res['poly_vs_rbox_iou'] = dict(min=round(float(pi.min()), 4), p1=round(float(np.percentile(pi, 1)), 4),
                                           p50=round(float(np.median(pi)), 4), mean=round(float(pi.mean()), 4),
                                           frac_lt_0p9=round(float((pi < 0.9).mean()), 4))
        res['n_hbb_checked'] = hbb_tot
        if hbb_tot:
            res['hbb_match_ratio'] = round(hbb_ok / hbb_tot, 4)
        if bounds:
            xy = np.asarray(bounds)
            res['center_xy'] = dict(min_x=round(float(xy[:, 0].min()), 1), max_x=round(float(xy[:, 0].max()), 1),
                                    min_y=round(float(xy[:, 1].min()), 1), max_y=round(float(xy[:, 1].max()), 1))
            if res.get('scene_meta', {}).get('width'):
                W, H = res['scene_meta']['width'], res['scene_meta']['height']
            else:
                W = H = 1024
            res['bounds_ref'] = [W, H]
            res['frac_center_out_of_bounds'] = round(float(((xy[:, 0] < 0) | (xy[:, 0] > W) |
                                                             (xy[:, 1] < 0) | (xy[:, 1] > H)).mean()), 4)

        # ---------- 与 GT 图片集对齐 ----------
        if gt_images and ids and isinstance(ids[0], str):
            name_set = set(map(str, ids))
            res['gt_align'] = dict(
                n_pred_images=len(name_set), n_gt_images=len(gt_images),
                n_common=len(name_set & gt_images),
                n_pred_only=len(name_set - gt_images), n_gt_only=len(gt_images - name_set))
    except Exception as e:  # noqa: BLE001
        res['error'] = '%s: %s' % (type(e).__name__, e)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/data1/wzh26/code_obb/audit/schema_report.json')
    ap.add_argument('--max-records', type=int, default=4000)
    args = ap.parse_args()

    gt_images = None
    if os.path.exists(GT_V3):
        g = json.load(open(GT_V3))
        gt_images = set(im['file_name'] for im in g['images'])
        print('[gt] v3 test images:', len(gt_images), flush=True)

    reports = []
    for name, path in TARGETS:
        r = analyse(name, path, gt_images, max_records=args.max_records)
        reports.append(r)
        print('[audit] %-34s %s' % (name, r.get('error') or
              'recs=%s preds=%s type=%s' % (r.get('n_records_sampled'), r.get('n_preds_sampled'), r.get('top_type'))),
              flush=True)
    with open(args.out, 'w') as f:
        json.dump(reports, f, ensure_ascii=False, indent=1)
    print('\n-> %s' % args.out)

    # 精简表
    hdr = ['name', 'type', 'n_rec', 'n_pred', 'id_key', 'score_key', 'n_ge_0.3', 'angle', 'le90', 'polyIoU_p1', 'hbb', 'outbnd']
    print('\n' + ' | '.join(hdr))
    for r in reports:
        if r.get('error'):
            print('%-34s ERROR %s' % (r['name'], r['error'][:80]))
            continue
        pi = r.get('poly_vs_rbox_iou') or {}
        print(' | '.join(str(x) for x in [
            r['name'], r.get('top_type'), r.get('n_records_sampled'), r.get('n_preds_sampled'),
            (list(r.get('id_keys') or {}) or ['-'])[0],
            (list(r.get('score_keys') or {}) or ['-'])[0],
            r.get('n_ge_0.3'), r.get('angle_unit_guess'),
            r.get('le90_ratio_w_ge_h'), pi.get('p1'), r.get('hbb_match_ratio'),
            r.get('frac_center_out_of_bounds')]))


if __name__ == '__main__':
    sys.exit(main())
