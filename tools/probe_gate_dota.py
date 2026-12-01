"""DOTA 上的门控信号探针：PEAR 已有的证据能不能预测"该不该动某个分量"？

对每个 survivor 计算（全部来自模块内部，**零新增参数**）：
  · 逐边统计 statistics(logits) 12 维：每边的峰值概率 / 熵 / 命中率
  · features() 19 维：含 4 组似然对比（不移动 / 加倍移动 / 不缩放 / 加倍缩放）
并计算真值收益：
  Δsize = IoU(只改尺寸) − IoU(b)，Δcenter、Δtheta、Δfull 同理
输出每个特征对"该分量是否正收益"的 AUC，用来判断门控该按什么下刀。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, '/data1/wzh26/code_obb')
sys.path.insert(0, '/data1/wzh26/code_obb/module/V9_stats_release')

from eps_refiner_v9.refiner import profiles, project                       # noqa: E402
from eps_refiner_v9.policy9 import inputs9, statistics                    # noqa: E402
from eps_refiner_v9.evidence8 import features                              # noqa: E402
from module.pear import load_pear_rok, apply_gains_rok, voting_coordinates  # noqa: E402
from hook.adapters import enr_from_ultralytics                              # noqa: E402
from obbdata import reader                                                  # noqa: E402
from obbdata.canonical import obb_iou_matrix, to_canonical                  # noqa: E402

def stem(x):
    return os.path.splitext(os.path.basename(str(x)))[0]


def auc(score, label):
    score = np.asarray(score, np.float64); label = np.asarray(label, bool)
    if label.sum() == 0 or (~label).sum() == 0:
        return None
    order = np.argsort(score); ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    n1, n0 = int(label.sum()), int((~label).sum())
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--ann', required=True)
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--pool-thr', type=float, default=0.01)
    ap.add_argument('--group-iou', type=float, default=0.1)
    ap.add_argument('--max-num', type=int, default=300)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    m = load_pear_rok(checkpoint=a.ckpt, device=str(dev))

    gt, _ = reader.load_gt_as_file_name(a.ann)
    gt = {stem(k): v for k, v in gt.items()}
    ds = reader.load(a.pred)
    items = [it for it in ds['items'] if stem(it['key']) in gt and len(it['rbox'])]
    rng = np.random.RandomState(0); rng.shuffle(items)
    items = items[:a.n]

    rows = []
    for it in items:
        k = stem(it['key']); frame = (int(it['W'] or 1024), int(it['H'] or 1024))
        lbl = np.asarray(it['labels'], np.float64).reshape(-1)
        if len(lbl) != len(it['scores']):
            lbl = np.zeros(len(it['scores']))
        d7 = np.concatenate([to_canonical(it['rbox'], 'le90'), it['scores'][:, None], lbl[:, None]], 1)
        bd = enr_from_ultralytics(d7, frame=frame, group_iou=a.group_iou,
                                  score_thr=a.pool_thr, max_num=a.max_num)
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
            rgb = np.asarray(Image.open(os.path.join(a.img_dir, it['key'])).convert('RGB'))
            t_rgb = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().to(dev) / 255.0
            tb = torch.from_numpy(b.astype(np.float32)).to(dev)
            p = profiles(t_rgb, tb)
            lg = m.image_head.logits(p, tb)
            r = project(lg, tb)
            st = statistics(lg).cpu().numpy()
            ft = features(tb, r, lg).cpu().numpy()
            x = inputs9(features(tb, r, lg), statistics(lg), m.kind)
            g, _ = m.policy(x)
            arms = {}
            for nm, gm in (('full', (1, 1, 1)), ('center', (1, 0, 0)),
                           ('size', (0, 1, 0)), ('theta', (0, 0, 1))):
                gg = torch.zeros_like(g)
                for j, v in enumerate(gm):
                    if v:
                        gg[:, j] = g[:, j]
                arms[nm] = apply_gains_rok(tb, r, gg).cpu().numpy()
            rn = r.cpu().numpy()

        gb = gt[k]['rbox']; gl = np.asarray(gt[k].get('labels', []), np.int64)
        if len(gl) != len(gb):
            gl = np.zeros(len(gb), np.int64)
        sl_arr = np.asarray(sl, np.int64)
        idx = np.full(len(b), -1, np.int64); q0 = np.zeros(len(b)); ok = np.zeros(len(b), bool)
        for c in np.unique(sl_arr):
            mi = np.where(sl_arr == c)[0]; gi = np.where(gl == c)[0]
            if len(gi) == 0:
                continue
            M = obb_iou_matrix(b[mi], gb[gi])
            idx[mi] = gi[M.argmax(1)]; q0[mi] = M.max(1); ok[mi] = True
        if not ok.any():
            continue
        keep = ok & (q0 >= 0.3)
        if keep.sum() == 0:
            continue
        tgt = gb[idx[keep]]
        bb = b[keep]
        q = {nm: np.diag(obb_iou_matrix(v[keep], tgt)) for nm, v in arms.items()}
        for j, i in enumerate(np.where(keep)[0]):
            rows.append(dict(iou_b=float(q0[i]),
                             d_full=float(q['full'][j] - q0[i]),
                             d_size=float(q['size'][j] - q0[i]),
                             d_center=float(q['center'][j] - q0[i]),
                             d_theta=float(q['theta'][j] - q0[i]),
                             short=float(min(b[i, 2], b[i, 3])),
                             stats=st[i].tolist(), feats=ft[i].tolist()))
        if len(rows) % 2000 < 40:
            print('  %d 框' % len(rows), flush=True)

    R = rows
    st = np.array([r['stats'] for r in R]); ft = np.array([r['feats'] for r in R])
    res = dict(n_boxes=len(R))
    names_st = ['s%d' % j for j in range(st.shape[1])]
    names_ft = ['f%d' % j for j in range(ft.shape[1])]
    for comp in ('size', 'center', 'theta', 'full'):
        y = np.array([r['d_' + comp] > 0.002 for r in R])
        best = []
        for j, nm in enumerate(names_st + names_ft):
            col = np.concatenate([st, ft], 1)[:, j]
            v = auc(col, y)
            if v is not None:
                best.append((nm, round(max(v, 1 - v), 3), 'pos' if v > 0.5 else 'neg'))
        best.sort(key=lambda x: -x[1])
        res['gate_auc_' + comp] = dict(base_rate=round(float(y.mean()), 3), top=best[:6])
    res['gain_rates'] = {c: round(float(np.mean([r['d_' + c] > 0.002 for r in R])), 3)
                         for c in ('full', 'size', 'center', 'theta')}
    res['mean_gain'] = {c: round(float(np.mean([r['d_' + c] for r in R])), 4)
                        for c in ('full', 'size', 'center', 'theta')}
    json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'n_boxes'}, ensure_ascii=False, indent=1)[:1800])


if __name__ == '__main__':
    main()
