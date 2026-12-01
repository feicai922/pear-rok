"""快速评测：stage-1 缓存（多进程）+ 各臂纯代数化。

慢的原因（旧实现）：每图都要重跑 ENR + 投票 + 精修器前向，ORCNN 每图 300 候选，
串行 Python 下 1.4 s/tile × 5000 tile ≈ 2 小时。

新做法：
  A) 一次性缓存（多进程）：每个 tile 只算 **b（ENR+投票后的参考框）、r（几何读出）、
     19 维证据、分数/类别、与 GT 的同类最近匹配** → 落 npz；
  B) 各臂 **纯 numpy 代数**：g = policy(证据)（一次性批量前向），然后
     identity / RoK / RoK-MG / λ 全部是 b + g⊙(r−b) 的逐元素运算 → 秒级；
  C) AP 用一次性缓存好的逐图 IoU 矩阵，多类多阈值复用。

用法：
  python tools/fast_eval.py cache --pred <dump.jsonl> --ann <gt.json> --img-dir <tiles> \
      --ckpt <pear3.pth> --out work_dirs/cache_orcnn --workers 12 [--limit N]
  python tools/fast_eval.py eval --cache work_dirs/cache_orcnn --ckpt <pear3.pth> \
      --out work_dirs/fast_orcnn
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, '/data1/wzh26/code_obb')
sys.path.insert(0, '/data1/wzh26/code_obb/module/V9_stats_release')


def stem(x):
    return osp.splitext(osp.basename(str(x)))[0]


# ---------------- stage A: 缓存 ----------------
def _work(job):
    import torch
    from PIL import Image
    from eps_refiner_v9.refiner import profiles, project
    from eps_refiner_v9.policy9 import statistics, inputs9
    from eps_refiner_v9.evidence8 import features
    from module.pear import load_pear_rok, voting_coordinates
    from hook.adapters import enr_from_ultralytics
    from obbdata.canonical import to_canonical, obb_iou_matrix

    (lines, ann, img_dir, ckpt, group_iou, max_num, pool_thr, dev_s) = job
    dev = torch.device(dev_s)
    m = load_pear_rok(checkpoint=ckpt, device=dev_s)
    gt_raw, _ = None, None
    from obbdata import reader
    gt_raw, _ = reader.load_gt_as_file_name(ann)
    gt = {stem(k): (v['rbox'], np.asarray(v.get('labels', []), np.int64)) for k, v in gt_raw.items()}
    out = []
    for line in lines:
        r = json.loads(line)
        k = stem(r.get('file_name') or r.get('tile'))
        if k not in gt:
            continue
        preds = r.get('predictions') or []
        if not preds:
            continue
        b5 = np.array([p['rbox'] for p in preds], np.float64)
        sc = np.array([p['score'] for p in preds], np.float64)
        lb = np.array([p.get('class_id', 0) for p in preds], np.int64)
        fr = tuple(r.get('frame') or (1024, 1024))
        d7 = np.concatenate([to_canonical(b5, 'le90'), sc[:, None], lb[:, None]], 1)
        bd = enr_from_ultralytics(d7, frame=fr, group_iou=group_iou, score_thr=pool_thr, max_num=max_num)
        if len(bd) == 0:
            continue
        sb, ss, sl = bd.survivors()
        if len(sb) == 0:
            continue
        with torch.no_grad():
            b = voting_coordinates(torch.from_numpy(bd.boxes.astype(np.float32)).to(dev),
                                   torch.from_numpy(bd.scores.astype(np.float32)).to(dev),
                                   torch.from_numpy(bd.labels.astype(np.int64)).to(dev),
                                   torch.from_numpy(bd.keep.astype(np.int64)).to(dev),
                                   -1, float(bd.nms_iou)).cpu().numpy()
            rgb = np.asarray(Image.open(osp.join(img_dir, r.get('file_name') or r.get('tile'))).convert('RGB'))
            t_rgb = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().to(dev) / 255.0
            tb = torch.from_numpy(b.astype(np.float32)).to(dev)
            logits = m.image_head.logits(profiles(t_rgb, tb), tb)
            rr = project(logits, tb)
            x = inputs9(features(tb, rr, logits), statistics(logits), m.kind)
        gb, gl = gt[k]
        sl_a = np.asarray(sl, np.int64)
        idx = np.full(len(b), -1, np.int64)
        q0 = np.zeros(len(b))
        for c in np.unique(sl_a):
            mi = np.where(sl_a == c)[0]
            gi = np.where(gl == c)[0]
            if len(gi) == 0:
                continue
            M = obb_iou_matrix(b[mi], gb[gi])
            idx[mi] = gi[M.argmax(1)]
            q0[mi] = M.max(1)
        out.append(dict(tile=k, b=b.astype(np.float32), s=ss.astype(np.float32),
                        l=sl_a, r=rr.cpu().numpy().astype(np.float32),
                        feat=x.cpu().numpy().astype(np.float32),
                        gt_idx=idx, gt_iou=q0.astype(np.float32),
                        gt_box=gb.astype(np.float32), gt_lab=gl, frame=fr))
    return out


def cmd_cache(a):
    from multiprocessing import Pool
    lines = open(a.pred).readlines()
    if a.limit:
        lines = lines[:a.limit]
    n = max(a.workers, 1)
    chunks = [lines[i::n] for i in range(n)]
    jobs = [(c, a.ann, a.img_dir, a.ckpt, a.group_iou, a.max_num, a.pool_thr, 'cpu') for c in chunks]
    os.makedirs(a.out, exist_ok=True)
    recs = []
    with Pool(n) as pool:
        for i, part in enumerate(pool.imap_unordered(_work, jobs)):
            recs.extend(part)
            print('  worker %d/%d 累计 %d tile' % (i + 1, n, len(recs)), flush=True)
    np.save(osp.join(a.out, 'cache.npy'), np.array(recs, dtype=object), allow_pickle=True)
    print('[done] 缓存 %d tile -> %s' % (len(recs), a.out))


# ---------------- stage B: 臂 + AP ----------------
def _ap_multiclass(recs, key, thr, score_thr):
    """key: 指向 recs 中框数组的字段名（b 或 arm 名）。"""
    cls_aps = []
    classes = sorted({int(c) for r in recs for c in np.unique(r['l'])})
    for c in classes:
        scs, tps, ngt = [], [], 0
        for r in recs:
            m = r['l'] == c
            gtm = r['gt_lab'] == c
            n_gt = int((gtm & (r['gt_idx'] >= 0)).sum())
            if n_gt == 0:
                continue
            ngt += n_gt
            if not m.any():
                continue
            d = r[key][m]
            s = r['s'][m]
            order = np.argsort(-s)
            used = np.zeros(len(r['gt_box']), bool)
            tp = np.zeros(len(d), bool)
            ious = r['ious_all'][m]
            for t in order:
                cand = np.where((r['gt_lab'] == c) & (~used))[0]
                if len(cand) == 0:
                    break
                j = cand[np.argmax(ious[t, cand])]
                if ious[t, j] >= thr:
                    tp[t] = True
                    used[j] = True
            scs.append(s)
            tps.append(tp)
        if ngt == 0:
            continue
        sc = np.concatenate(scs) if scs else np.zeros(0)
        tpv = np.concatenate(tps) if tps else np.zeros(0, bool)
        if len(sc) == 0:
            cls_aps.append(0.0)
            continue
        o = np.argsort(-sc)
        tpv = tpv[o]
        csum = np.cumsum(tpv)
        prec = csum / np.arange(1, len(tpv) + 1)
        rec = csum / max(ngt, 1)
        ap = 0.0
        for i in range(len(prec)):
            r_ = rec[i]
            pprev = prec[i - 1] if i else 0.0
            if i == 0 or r_ != rec[i - 1]:
                ap += (r_ - (rec[i - 1] if i else 0.0)) * prec[i]
        cls_aps.append(ap)
    return float(np.mean(cls_aps)) if cls_aps else 0.0


def cmd_eval(a):
    import torch
    from module.pear import load_pear_rok, apply_gains_rok
    from obbdata.canonical import obb_iou_matrix
    recs = list(np.load(osp.join(a.cache, 'cache.npy'), allow_pickle=True))
    print('[data] %d tile' % len(recs), flush=True)
    # 预计算每 tile 的 (det, gt) IoU（对 b 而言；各臂框不同 → 需按臂算，见下）
    m = load_pear_rok(checkpoint=a.ckpt, device='cpu')
    X = torch.from_numpy(np.concatenate([r['feat'] for r in recs]).astype(np.float32))
    with torch.no_grad():
        g, _ = m.policy(X)
    g = g.numpy()
    off = 0
    for r in recs:
        n = len(r['b'])
        r['g'] = g[off:off + n]
        off += n
    # 各臂
    def build(name, fn):
        for r in recs:
            r[name] = fn(r).astype(np.float32)
    def _g_like(r, mod):
        gg = r['g'].copy()
        mod(gg, r)
        return apply_gains_rok(torch.from_numpy(r['b']), torch.from_numpy(r['r']), torch.from_numpy(gg)).numpy()
    build('rok', lambda r: _g_like(r, lambda gg, rr: None))
    build('identity', lambda r: r['b'])
    for lam in (0.25, 0.5):
        build('rok_lam%g' % lam, lambda r, lam=lam: r['b'] + lam * (_g_like(r, lambda gg, rr: None) - r['b']))
    def _mg(r, ts, tz, ta):
        gg = r['g'].copy()
        sh = np.linalg.norm(r['r'][:, :2] - r['b'][:, :2], axis=1) / np.sqrt(np.maximum(r['b'][:, 2] * r['b'][:, 3], 1e-6))
        sz = np.abs(r['r'][:, 2:4] - r['b'][:, 2:4]) / np.maximum(r['b'][:, 2:4], 1e-6)
        dth = (r['r'][:, 4] - r['b'][:, 4] + math.pi / 2) % math.pi - math.pi / 2
        if ts > 0:
            gg[sh < ts, 0] = 0
        if tz > 0:
            gg[sz.mean(1) < tz, 1] = 0
        if ta > 0:
            gg[np.abs(dth) < ta, 2] = 0
        return apply_gains_rok(torch.from_numpy(r['b']), torch.from_numpy(r['r']), torch.from_numpy(gg)).numpy()
    for (ts, tz, ta) in ((0.02, 0.02, 0.05), (0.05, 0.05, 0.05)):
        build('rok_mg%g_%g_%g' % (ts, tz, ta), lambda r, ts=ts, tz=tz, ta=ta: _mg(r, ts, tz, ta))
    # 逐臂算 IoU 矩阵（每 tile 一次）
    arms = ['identity', 'rok', 'rok_lam0.25', 'rok_lam0.5', 'rok_mg0.02_0.02_0.05', 'rok_mg0.05_0.05_0.05']
    rows = []
    for arm in arms:
        for r in recs:
            r['ious_all'] = obb_iou_matrix(r[arm], r['gt_box']).astype(np.float32)
        ap50 = _ap_multiclass(recs, arm, 0.5, a.score_thr)
        ap75 = _ap_multiclass(recs, arm, 0.75, a.score_thr)
        # DR/HPR（相对 b）
        dq, q0 = [], []
        for r in recs:
            ok = r['gt_idx'] >= 0
            if not ok.any():
                continue
            base = r['gt_iou'][ok]
            Mb = obb_iou_matrix(r[arm][ok], r['gt_box'][r['gt_idx'][ok]])
            dq.append(np.diag(Mb) - base)
            q0.append(base)
        dq = np.concatenate(dq) if dq else np.zeros(0)
        q0 = np.concatenate(q0) if q0 else np.zeros(0)
        rows.append(dict(arm=arm, mAP50=round(ap50, 4), mAP75=round(ap75, 4),
                         DR=round(float((dq < -0.01).mean()), 4) if len(dq) else None,
                         HPR=round(float((dq[q0 >= 0.85] >= -0.01).mean()), 4) if len(dq) and (q0 >= 0.85).any() else None))
        print('  %-24s mAP50 %.4f  mAP75 %.4f' % (arm, ap50, ap75), flush=True)
    rows.sort(key=lambda x: -x['mAP50'])
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(n_tile=len(recs), rows=rows), open(osp.join(a.out, 'summary.json'), 'w'),
              ensure_ascii=False, indent=1)
    print('%-26s %7s %7s %7s %7s' % ('arm', 'mAP50', 'mAP75', 'DR', 'HPR'))
    for r in rows:
        print('%-26s %7.4f %7.4f %7s %7s' % (r['arm'], r['mAP50'], r['mAP75'],
              r['DR'] if r['DR'] is not None else '-', r['HPR'] if r['HPR'] is not None else '-'))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('cache')
    c.add_argument('--pred', required=True)
    c.add_argument('--ann', required=True)
    c.add_argument('--img-dir', required=True)
    c.add_argument('--ckpt', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--workers', type=int, default=12)
    c.add_argument('--limit', type=int, default=0)
    c.add_argument('--group-iou', type=float, default=0.1)
    c.add_argument('--max-num', type=int, default=300)
    c.add_argument('--pool-thr', type=float, default=0.05)
    c.set_defaults(func=cmd_cache)
    e = sub.add_parser('eval')
    e.add_argument('--cache', required=True)
    e.add_argument('--ckpt', required=True)
    e.add_argument('--out', required=True)
    e.add_argument('--score-thr', type=float, default=0.05)
    e.set_defaults(func=cmd_eval)
    a = ap.parse_args()
    a.func(a)


if __name__ == '__main__':
    main()
