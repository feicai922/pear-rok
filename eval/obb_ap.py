"""统一 OBB 评测（CPU，纯 numpy + shapely），一个尺子量所有模型。

口径（与 rule-24 一致）：
  * 单一 GT 文件、单一 split；join 键优先 file_name（唯一安全键），退化到 image_id 时打印警告
  * 分数阈值 **显式传入并写进结果**，同时报预测框数
  * AP：全测试集 micro 汇总，按分数降序一对一心贪匹配（每个 GT 只匹配一次、取 IoU 最大且 >= thr）
  * IoU 阈值 0.5:0.05:0.95（10 点）取平均报 mAP@[.5:.95]；另报 AP50/AP75 与 DOTA 口径 [.5:.75]

用法：
  python eval/obb_ap.py --gt <gt.json> --pred <pred.jsonl|pred.json> [--score-thr 0.3] [--name xxx]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from obbdata import reader                      # noqa: E402
from obbdata.canonical import hbbs, obb_iou_matrix   # noqa: E402


def iou_matrix(det, gt, iou_mode='obb'):
    """单图 IoU 矩阵（与阈值无关，可跨阈值复用）。"""
    if iou_mode == 'obb':
        ious = obb_iou_matrix(det[:, :5], gt[:, :5])
    else:
        dh, gh = hbbs(det[:, :5]), hbbs(gt[:, :5])
        x1 = np.maximum(dh[:, None, 0], gh[None, :, 0])
        y1 = np.maximum(dh[:, None, 1], gh[None, :, 1])
        x2 = np.minimum(dh[:, None, 2], gh[None, :, 2])
        y2 = np.minimum(dh[:, None, 3], gh[None, :, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        aa = (dh[:, 2] - dh[:, 0]) * (dh[:, 3] - dh[:, 1])
        ab = (gh[:, 2] - gh[:, 0]) * (gh[:, 3] - gh[:, 1])
        ious = inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)
    return ious


def match_from_ious(det, ious, thr):
    # det: (N,6) = [cx,cy,w,h,theta,score]
    order = np.argsort(-det[:, 5], kind='stable')
    covered = np.zeros(ious.shape[1], bool)
    tp = np.zeros(len(det))
    if ious.shape[1] == 0:
        return det[:, 5], tp
    for i in order:
        if ious[i].max() >= thr:
            j = int(ious[i].argmax())
            if not covered[j]:
                covered[j] = True
                tp[i] = 1
    return det[:, 5], tp


def ap_from(scores, tps, n_gt):
    if n_gt == 0:
        return 0.0
    sc = np.concatenate(scores) if len(scores) else np.zeros(0)
    tp = np.concatenate(tps) if len(tps) else np.zeros(0)
    if len(sc) == 0:
        return 0.0
    order = np.argsort(-sc, kind='stable')
    tp = tp[order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0.], rec, [1.]])
    mpre = np.concatenate([[0.], prec, [0.]])
    for k in range(len(mpre) - 2, -1, -1):
        mpre[k] = max(mpre[k], mpre[k + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate(gt_path, pred_path, score_thr=0.3, iou_mode='obb', max_records=None, verbose=True,
             multiclass='auto'):
    gt, gt_meta = reader.load_gt_as_file_name(gt_path)
    pred_ds = reader.load(pred_path, max_records=max_records)
    pred_ds_meta = pred_ds['meta']
    # join
    by_name = {it['key']: it for it in pred_ds['items'] if it['key_kind'] == 'file_name'}
    by_id = {it['key']: it for it in pred_ds['items'] if it['key_kind'] == 'image_id'}
    by_scene = {it['key']: it for it in pred_ds['items'] if it['key_kind'] == 'scene'}
    join = None
    gt_name2id = {v['file_name']: k for k, v in gt.items()}
    if by_name:
        join = 'file_name'
        pred = {k: by_name[k] for k in gt_name2id if k in by_name}
    elif by_id:
        # 预测按 image_id 索引：用 GT 的 (file_name -> image_id) 把它对回 file_name
        join = 'image_id'
        pred = {}
        for fn, it in gt.items():
            gid = it['key']
            if gid in by_id:
                pred[fn] = by_id[gid]
    elif by_scene:
        join = 'scene'
        pred = {k: by_scene[k] for k in by_scene if k in gt}
    else:
        raise SystemExit('预测文件里没有可用 join 键: %s' % pred_ds['fmt'])

    n_pred = sum(int((it['scores'] >= score_thr).sum()) for it in pred.values())
    n_gt = int(sum(len(it['rbox']) for it in gt.values()))
    n_common = len(pred)
    missing = len(gt) - n_common

    # ---- 多类：按类别分别匹配再平均（DOTA 口径）----
    gt_labels = sorted({int(v) for it in gt.values() for v in np.asarray(it.get('labels', []), np.int64).tolist()})
    do_multi = (multiclass is True) or (multiclass == 'auto' and len(gt_labels) > 1)

    def _eval_subset(pred_sub, gt_sub, tag=''):
        thrs = np.round(np.arange(0.5, 0.96, 0.05), 2)
        cache = []
        for name, it in pred_sub.items():
            if len(it['rbox']) == 0:
                continue
            det = np.concatenate([it['rbox'], it['scores'][:, None]], 1)
            det = det[det[:, 5] >= score_thr]
            if len(det) == 0:
                continue
            g = gt_sub[name]['rbox']
            cache.append((det, iou_matrix(det, g, iou_mode) if len(g) else np.zeros((len(det), 0))))
        npred = sum(len(c[0]) for c in cache)
        ngt = int(sum(len(v['rbox']) for v in gt_sub.values()))
        aps = []
        for thr in thrs:
            scs, tps = [], []
            for det, ious in cache:
                s, t = match_from_ious(det, ious, thr)
                scs.append(s); tps.append(t)
            aps.append(ap_from(scs, tps, ngt))
        return aps, npred, ngt

    if do_multi:
        per_cls = {}
        for c in gt_labels:
            gt_c = {k: dict(rbox=v['rbox'][np.asarray(v['labels'], np.int64) == c] if len(v['rbox']) else v['rbox'])
                    for k, v in gt.items()}
            pred_c = {k: dict(rbox=v['rbox'][np.asarray(v['labels'], np.int64) == c] if len(v['rbox']) else v['rbox'],
                              scores=v['scores'][np.asarray(v['labels'], np.int64) == c] if len(v['rbox']) else v['scores'])
                      for k, v in pred.items()}
            aps, npred_c, ngt_c = _eval_subset(pred_c, gt_c)
            if ngt_c == 0:
                continue
            per_cls[c] = dict(n_gt=ngt_c, n_pred=int(npred_c),
                              AP50=round(aps[0], 4), AP75=round(aps[5], 4),
                              AP=round(float(np.mean(aps)), 4))
        mAP = float(np.mean([v['AP'] for v in per_cls.values()])) if per_cls else 0.0
        return dict(name=os.path.basename(os.path.dirname(pred_path)) or os.path.basename(pred_path),
                    gt=gt_path, pred=pred_path, fmt=pred_ds['fmt'], join=join,
                    score_thr=score_thr, iou_mode=iou_mode, multiclass=True,
                    n_gt=int(sum(v['n_gt'] for v in per_cls.values())),
                    n_pred=int(sum(v['n_pred'] for v in per_cls.values())),
                    n_common_images=n_common, n_gt_images=len(gt), n_classes=len(per_cls),
                    mAP=round(mAP, 4), mAP50=round(float(np.mean([v['AP50'] for v in per_cls.values()])), 4),
                    mAP75=round(float(np.mean([v['AP75'] for v in per_cls.values()])), 4),
                    per_class=per_cls, notes=pred_ds.get('notes', [])[:5])

    thrs = np.round(np.arange(0.5, 0.96, 0.05), 2)
    # 先把每图的 (det, iou 矩阵) 算一次，阈值只影响匹配不影响 IoU
    cache = []
    for name, it in pred.items():
        if len(it['rbox']) == 0:
            continue
        det = np.concatenate([it['rbox'], it['scores'][:, None]], 1)
        det = det[det[:, 5] >= score_thr]
        if len(det) == 0:
            continue
        g = gt[name]['rbox']
        cache.append((det, iou_matrix(det, g, iou_mode) if len(g) else np.zeros((len(det), 0))))
    aps = []
    for thr in thrs:
        scs, tps = [], []
        for det, ious in cache:
            s, t = match_from_ious(det, ious, thr)
            scs.append(s)
            tps.append(t)
        aps.append(ap_from(scs, tps, n_gt))
        if verbose:
            print('  IoU %.2f: AP %.4f' % (thr, aps[-1]), flush=True)
    res = dict(name=os.path.basename(os.path.dirname(pred_path)) or os.path.basename(pred_path),
               gt=gt_path, pred=pred_path, fmt=pred_ds['fmt'], join=join,
               score_thr=score_thr, iou_mode=iou_mode,
               n_gt=n_gt, n_pred=int(n_pred), boxes_per_img=round(n_pred / max(n_common, 1), 2),
               n_common_images=n_common, n_gt_images=len(gt), n_missing_images=missing,
               AP_per_iou=[round(a, 4) for a in aps], iou_thrs=list(map(float, thrs)),
               mAP_50_95=round(float(np.mean(aps)), 4),
               AP50=round(aps[0], 4), AP75=round(aps[5], 4),
               mAP_50_75=round(float(np.mean(aps[:6])), 4),
               notes=pred_ds.get('notes', [])[:5], meta=pred_ds_meta)
    if verbose:
        print(json.dumps({k: v for k, v in res.items() if k != 'notes'}, ensure_ascii=False, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', required=True)
    ap.add_argument('--pred', required=True)
    ap.add_argument('--score-thr', type=float, default=0.3)
    ap.add_argument('--iou-mode', choices=['obb', 'hbb'], default='obb')
    ap.add_argument('--max-records', type=int, default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    res = evaluate(a.gt, a.pred, a.score_thr, a.iou_mode, a.max_records)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)
        print('->', a.out)


if __name__ == '__main__':
    main()
