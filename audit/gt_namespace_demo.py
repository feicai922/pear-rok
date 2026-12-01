"""量化「同一份 COCO results，用错 GT 文件」的代价（issue 1.1）。

做法：拿一份按 image_id 索引的真实 COCO results（runs/gzda_v0_test_infer/p3_*.segm.json，
image_id 来自 gzda_v0 test 的 1..2399 命名空间），分别对
  (a) 正确 GT：gzda_v0 test（cat=0, id 1..2399）
  (b) 同内容但换了编号的 GT：gzda_v3 human_del annotations 版（cat=0, id 1..2399 带空洞）
  (c) v3 coco 版（cat=1, id 1..2066 连续）
评测同一个 HBB 口径（bbox），展示 (a)(b) 的差是"静默错配"，(c) 的差是"类目 id 不匹配"导致的硬崩。
用法: python audit/gt_namespace_demo.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, '/data1/wzh26/code_obb')
from obbdata import reader                      # noqa: E402
from obbdata.canonical import hbbs              # noqa: E402

PRED = '/data1/wzh26/runs/gzda_v0_test_infer/p3_scnet-r101.bbox.json'
GTS = {
    'gzda_v0 (id 1..2399, cat=0)': '/data1/wzh26/data/gzda_v0/coco_label/annotations/instances_test.json',
    'v3 annotations (id 1..2399 带空洞, cat=0)': '/data1/wzh26/data/gzda_v3_human_del/annotations/instances_test.json',
    'v3 coco (id 1..2066, cat=1)': '/data1/wzh26/data/gzda_v3_human_del/coco/instances_test.json',
}


def load_pred(path):
    by = {}
    for r in json.load(open(path)):
        by.setdefault(int(r['image_id']), []).append(r)
    return by


def hbb_of(r, W, H):
    x, y, w, h = r['bbox']
    return np.array([x, y, x + w, y + h], float)


def hbb_iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def ap50(gt_map, pred_map, thr=0.5, score_thr=0.3, cat=None):
    n_gt = sum(len(v['bboxes']) for v in gt_map.values())
    scs, tps = [], []
    for iid, g in gt_map.items():
        det = pred_map.get(iid, [])
        det = [d for d in det if d['score'] >= score_thr and (cat is None or int(d['category_id']) in cat)]
        if not det:
            continue
        db = np.stack([hbb_of(d, 0, 0) for d in det])
        ds = np.array([d['score'] for d in det])
        gb = g['bboxes']
        M = hbb_iou(db, gb) if len(gb) else np.zeros((len(db), 0))
        order = np.argsort(-ds, kind='stable'); cov = np.zeros(len(gb), bool); tp = np.zeros(len(db))
        if len(gb):
            for i in order:
                if M[i].max() >= thr:
                    j = int(M[i].argmax())
                    if not cov[j]:
                        cov[j] = True; tp[i] = 1
        scs.append(ds); tps.append(tp)
    if not scs or n_gt == 0:
        return 0.0, n_gt
    sc = np.concatenate(scs); tp = np.concatenate(tps)
    o = np.argsort(-sc, kind='stable'); tp = tp[o]
    ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mr = np.concatenate([[0.], rec, [1.]]); mp = np.concatenate([[0.], prec, [0.]])
    for k in range(len(mp) - 2, -1, -1):
        mp[k] = max(mp[k], mp[k + 1])
    idx = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[idx + 1] - mr[idx]) * mp[idx + 1])), n_gt


def main():
    pred = load_pred(PRED)
    print('预测文件 %s : %d 图 %d 框（image_id 命名空间 = 生成它的 GT）'
          % (os.path.basename(PRED), len(pred), sum(len(v) for v in pred.values())))
    rows = []
    for name, p in GTS.items():
        ds = reader.load(p)
        gm = {it['key']: dict(bboxes=hbbs(it['rbox']) if len(it['rbox']) else np.zeros((0, 4)),
                             names=it['file_name']) for it in ds['items']}
        cats = set(c['id'] for c in (ds['meta'].get('categories') or []))
        ap, ngt = ap50(gm, pred, cat=cats)
        common = len(set(gm) & set(pred))
        same = sum(1 for i in set(gm) & set(pred) if gm[i]['names'] == pred[i][0].get('file_name', gm[i]['names']))
        rows.append(dict(gt=name, n_gt=len(gm), n_gt_boxes=ngt, common_ids=common,
                         id_maps_to_same_tile='%d/%d' % (same, common), AP50=round(ap, 4),
                         cats=sorted(cats)))
    for r in rows:
        print('  %-46s ids=%4d 共同id=%4d 同图=%s  GT框=%6d  AP50=%.4f  cats=%s'
              % (r['gt'][:46], r['n_gt'], r['common_ids'], r['id_maps_to_same_tile'], r['n_gt_boxes'], r['AP50'], r['cats']))
    base = rows[0]['AP50']
    print('\n相对"正确 GT"的偏差：')
    for r in rows[1:]:
        print('  %-46s %+.4f' % (r['gt'][:46], r['AP50'] - base))


if __name__ == '__main__':
    main()
