"""按 tile 配对 bootstrap：判断两个臂的 mAP 差异是否显著（多类，DOTA 口径）。

做法：
  1) 一次性缓存每张图 × 每个类别的 (检测框, 与 GT 的 IoU 矩阵, GT 数)；
  2) 每次迭代对 **tile 有放回重采样**，只做匹配与 AP 累积（不重算 IoU）；
  3) 报告 ΔmAP50 / ΔmAP75 的均值、95% CI、P(Δ ≤ 0)。

用法：
  python tools/bootstrap_dota.py --gt .../gt_subset.json \
      --a .../pred_identity.json --b .../pred_v9_3dim.json --iters 500 --thrs 0.5,0.75
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, '/data1/wzh26/code_obb')
from eval.obb_ap import ap_from, match_from_ious          # noqa: E402
from obbdata.canonical import obb_iou_matrix               # noqa: E402


def load_arm(path, score_thr):
    """返回 {image_id: (rbox (N,5), scores (N,), labels (N,))}"""
    dets = {}
    for r in json.load(open(path)):
        if r.get('score', 0) < score_thr:
            continue
        iid = int(r['image_id'])
        rb = r.get('rbox5')
        if rb is None:
            bb = r['bbox']
            rb = [bb[0] + bb[2] / 2, bb[1] + bb[3] / 2, bb[2], bb[3], 0.0]
        d = dets.setdefault(iid, ([], [], []))
        d[0].append(rb)
        d[1].append(r.get('score', 1.0))
        d[2].append(int(r.get('category_id', 0)))
    return {k: (np.asarray(v[0], np.float64).reshape(-1, 5), np.asarray(v[1], np.float64),
                np.asarray(v[2], np.int64)) for k, v in dets.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', required=True)
    ap.add_argument('--a', required=True, help='基线臂（如 identity）')
    ap.add_argument('--b', required=True, help='对比臂（如 rok）')
    ap.add_argument('--score-thr', type=float, default=0.05)
    ap.add_argument('--iters', type=int, default=500)
    ap.add_argument('--thrs', default='0.5,0.75')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    thrs = [float(x) for x in a.thrs.split(',')]

    g = json.load(open(a.gt))
    img_ids = [int(im['id']) for im in g['images']]
    gt = {}
    for an in g['annotations']:
        rb = an.get('bbox')
        if rb is None or len(rb) != 5:
            continue
        d = gt.setdefault(int(an['image_id']), ([], []))
        d[0].append(rb)
        d[1].append(int(an.get('category_id', 0)))
    gt = {k: (np.asarray(v[0], np.float64).reshape(-1, 5), np.asarray(v[1], np.int64))
          for k, v in gt.items()}

    def cache(pred_path):
        dets = load_arm(pred_path, a.score_thr)
        out = {}                                   # (iid, cls) -> (det, ious, ngt)
        for iid in img_ids:
            gb, gl = gt.get(iid, (np.zeros((0, 5)), np.zeros(0, np.int64)))
            db, ds, dl = dets.get(iid, (np.zeros((0, 5)), np.zeros(0), np.zeros(0, np.int64)))
            for c in np.unique(np.concatenate([gl, dl])) if (len(gl) or len(dl)) else []:
                gm = gl == c
                dm = dl == c
                ng = int(gm.sum())
                if ng == 0 and dm.sum() == 0:
                    continue
                d = np.concatenate([db[dm], ds[dm][:, None]], 1) if dm.any() else np.zeros((0, 6))
                iou = obb_iou_matrix(d[:, :5], gb[gm]) if (len(d) and ng) else np.zeros((len(d), ng))
                out[(iid, int(c))] = (d, iou, ng)
        return out

    ca, cb = cache(a.a), cache(a.b)
    keys = sorted(set(ca) | set(cb))
    cls_of = np.array([k[1] for k in keys])
    iid_of = np.array([k[0] for k in keys])
    classes = sorted(set(cls_of.tolist()))

    def ap_of(cache_, idx, thr):
        """idx: 采样得到的 tile 下标（图像 id 数组）"""
        aps = []
        for c in classes:
            m = cls_of == c
            scs, tps, ngt = [], [], 0
            for i in np.where(m)[0]:
                iid = iid_of[i]
                if iid not in idx:
                    continue
                rec = cache_.get(keys[i])
                if rec is None:
                    continue
                d, iou, ng = rec
                ngt += ng
                if len(d):
                    s, t = match_from_ious(d, iou, thr)
                    scs.append(s)
                    tps.append(t)
            if ngt == 0:
                continue
            aps.append(ap_from(scs, tps, ngt))
        return float(np.mean(aps)) if aps else 0.0

    rng = np.random.RandomState(a.seed)
    base_idx = np.array(img_ids)
    deltas = {t: [] for t in thrs}
    for it in range(a.iters):
        samp = rng.choice(base_idx, size=len(base_idx), replace=True)
        present = set(samp.tolist())
        for t in thrs:
            da = ap_of(ca, present, t)
            db = ap_of(cb, present, t)
            deltas[t].append(db - da)
        if (it + 1) % 25 == 0:
            print('  %d/%d' % (it + 1, a.iters), flush=True)

    res = dict(gt=a.gt, base=a.a, cmp=a.b, n_images=len(img_ids), iters=a.iters,
               score_thr=a.score_thr, stats={})
    for t in thrs:
        d = np.asarray(deltas[t]) * 100
        res['stats']['AP%g' % (t * 100)] = dict(
            mean=round(float(d.mean()), 4),
            ci_lo=round(float(np.percentile(d, 2.5)), 4),
            ci_hi=round(float(np.percentile(d, 97.5)), 4),
            p_le0=round(float((d <= 0).mean()), 4),
            win_rate=round(float((d > 0).mean()), 4))
    print(json.dumps(res['stats'], ensure_ascii=False, indent=1))
    if a.out:
        json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)
        print('->', a.out)


if __name__ == '__main__':
    main()
