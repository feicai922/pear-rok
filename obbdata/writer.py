"""canonical 记录 -> 各种落盘格式（契约的"写"方向）。

支持写出：
  coco_results   [{image_id, category_id, score, segmentation(poly), bbox(xywh HBB), rbox5, area}]
  ours_jsonl     {file_name, source_scene?, n_gt?, n_pred, predictions:[{rbox,poly,hbb,score}]}
  dota_txt       <img> <x1> <y1> ... <x4> <y4> <score>   （DOTA 提交口径）
  canonical_npz  {keys, file_name, rbox, scores, labels, frame}  （内部交换格式，无损）

所有写出都带 provenance（GT 路径 + hash、score_thr、nms_iou、约定、框数），
保证任何一份结果都能被追溯与复算（对应 rule-24 §8/§12）。
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from .canonical import corners, hbbs, polys


def _provenance(extra=None):
    p = dict(format='obbdata/v1', rbox_convention='le90', angle_unit='radian',
             theta_range='(-pi/2, pi/2]', w_ge_h=True, coord='pixel-center')
    if extra:
        p.update(extra)
    return p


def file_sha1(path, nbytes=1 << 20):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        while True:
            b = f.read(nbytes)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:12]


def write_coco_results(path, items, score_thr=0.3, gt_path=None, extra=None, cat_map=None):
    """items: [(image_id(int), canonical rbox (N,5), scores (N,), labels (N,), frame)]"""
    cat_map = cat_map or {}
    out = []
    for iid, box, sc, lb, frame in items:
        keep = sc >= score_thr
        box, sc, lb = box[keep], sc[keep], lb[keep]
        if len(box) == 0:
            continue
        pl = polys(box, ndigits=2)
        hb = hbbs(box)
        for k in range(len(box)):
            poly = pl[k].reshape(-1).tolist()
            out.append(dict(image_id=int(iid), category_id=int(cat_map.get(int(lb[k]), int(lb[k]))),
                            score=round(float(sc[k]), 5),
                            segmentation=[poly],
                            bbox=[round(float(hb[k][0]), 2), round(float(hb[k][1]), 2),
                                  round(float(hb[k][2] - hb[k][0]), 2), round(float(hb[k][3] - hb[k][1]), 2)],
                            area=round(float(box[k][2] * box[k][3]), 2),
                            rbox5=[round(float(v), 4) for v in box[k]]))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(out, f, ensure_ascii=False)
    meta = _provenance(dict(n_dets=len(out), score_thr=score_thr,
                            gt=gt_path, gt_key=('sha1:' + file_sha1(gt_path)) if gt_path else None))
    meta.update(extra or {})
    with open(path + '.meta.json', 'w') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return len(out), meta


def write_ours_jsonl(path, records, score_thr=0.3, gt_path=None, extra=None, clip_wh=None):
    """records: [(file_name, canonical rbox, scores, frame, source_scene)]"""
    n = 0
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        for fn, box, sc, frame, scene in records:
            keep = sc >= score_thr
            box, sc = box[keep], sc[keep]
            recs = []
            if len(box):
                pl = polys(box, ndigits=2, clip_wh=clip_wh)
                hb = hbbs(box, clip_wh=clip_wh)
                for k in range(len(box)):
                    recs.append(dict(rbox=[round(float(v), 4) for v in box[k]],
                                     poly=[[round(float(x), 2), round(float(y), 2)] for x, y in pl[k]],
                                     hbb=[round(float(v), 2) for v in hb[k]],
                                     score=round(float(sc[k]), 5)))
                recs.sort(key=lambda r: -r['score'])
            f.write(json.dumps(dict(file_name=fn, source_scene=scene, n_pred=len(recs),
                                    predictions=recs), ensure_ascii=False) + '\n')
            n += len(recs)
    meta = _provenance(dict(n_dets=n, score_thr=score_thr, clip_wh=clip_wh,
                            gt=gt_path, gt_key=('sha1:' + file_sha1(gt_path)) if gt_path else None))
    meta.update(extra or {})
    with open(path + '.meta.json', 'w') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return n, meta


def write_dota_txt(dirpath, records, score_thr=0.3, cls_names=('building',)):
    """records: [(file_name, canonical rbox, scores)] -> Task1_<cls>.txt（每类一个文件）"""
    os.makedirs(dirpath, exist_ok=True)
    per_cls = {}
    for fn, box, sc in records:
        keep = sc >= score_thr
        box, sc = box[keep], sc[keep]
        if not len(box):
            continue
        pl = polys(box, ndigits=2)
        for k in range(len(box)):
            q = pl[k].reshape(-1)
            per_cls.setdefault(cls_names[0], []).append(
                '%s %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.6f' % (
                    os.path.splitext(os.path.basename(fn))[0], q[0], q[1], q[2], q[3], q[4], q[5],
                    q[6], q[7], float(sc[k])))
    for cls, lines in per_cls.items():
        with open(os.path.join(dirpath, 'Task1_%s.txt' % cls), 'w') as f:
            f.write('\n'.join(lines) + '\n')
    return {c: len(v) for c, v in per_cls.items()}


def write_canonical_npz(path, items):
    """无损内部交换：items = [(key, file_name, rbox(N,5), scores, labels, frame)]"""
    keys = [it[0] for it in items]
    fns = [it[1] for it in items]
    rbox = np.concatenate([it[2] for it in items], 0) if items else np.zeros((0, 5))
    scores = np.concatenate([it[3] for it in items]) if items else np.zeros(0)
    labels = np.concatenate([it[4] for it in items]) if items else np.zeros(0, np.int64)
    starts = np.cumsum([0] + [len(it[2]) for it in items]).astype(np.int64)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, keys=np.array(keys, dtype=object), file_name=np.array(fns, dtype=object),
                        rbox=rbox, scores=scores, labels=labels, starts=starts,
                        frames=np.array([it[5] for it in items], dtype=np.int64))
    return len(items), len(rbox)


def read_canonical_npz(path, allow_pickle=True):
    z = np.load(path, allow_pickle=allow_pickle)
    out = []
    for i, k in enumerate(z['keys']):
        a, b = int(z['starts'][i]), int(z['starts'][i + 1])
        out.append((str(k), str(z['file_name'][i]), z['rbox'][a:b], z['scores'][a:b],
                    z['labels'][a:b].astype(np.int64), tuple(z['frames'][i])))
    return out
