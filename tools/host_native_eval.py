"""mmrotate 宿主（原生 keep）上的 PEAR+RoK 多臂评测：与 host_yolo_eval 同口径，但用真实 NMS 记录。

输入：tools/mmrotate_dump.py 的 predictions.jsonl（boxes/scores/labels/keep/nms_iou）
臂：identity(投票框) / RoK 全强度 / λ 网格 / 只中心 / RoK-MG 幅度门控
指标：多类 mAP50/75 + DR/HPR（同类最近 GT）
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, '/data1/wzh26/code_obb')
sys.path.insert(0, '/data1/wzh26/code_obb/module/V9_stats_release')

from eps_refiner_v9.refiner import profiles, project                 # noqa: E402
from eps_refiner_v9.policy9 import inputs9, statistics               # noqa: E402
from eps_refiner_v9.evidence8 import features                         # noqa: E402
from module.pear import load_pear_rok, apply_gains_rok, voting_coordinates  # noqa: E402
from hook.bundle import PostNMSBundle                                 # noqa: E402
from obbdata import reader, writer                                    # noqa: E402
from obbdata.canonical import obb_iou_matrix, to_canonical            # noqa: E402
from eval.obb_ap import evaluate                                      # noqa: E402


def stem(x):
    return os.path.splitext(os.path.basename(str(x)))[0]


def pair_iou(a, b):
    a = np.asarray(a, np.float64).reshape(-1, 5)
    b = np.asarray(b, np.float64).reshape(-1, 5)
    if len(a) == 0 or len(b) == 0:
        return np.zeros(len(a))
    return np.diag(obb_iou_matrix(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--ann', required=True)
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--lams', default='0.25,0.5')
    ap.add_argument('--mag-gates', default='0.02,0.02,0.05;0.05,0.05,0.05')
    ap.add_argument('--score-thr', type=float, default=0.05)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    m = load_pear_rok(checkpoint=a.ckpt, device=str(dev))

    gt_raw, _ = reader.load_gt_as_file_name(a.ann)
    gt = {stem(k): v for k, v in gt_raw.items()}
    g = json.load(open(a.ann))
    id_of = {stem(im.get('file_name', im.get('filename', ''))): int(im['id']) for im in g['images']}

    lams = [float(x) for x in a.lams.split(',') if x.strip()]
    mag_gates = [tuple(float(v) for v in s.split(',')) for s in a.mag_gates.split(';') if s.strip()]
    arms, dh, n_used = {}, {}, 0
    lines = open(a.pred).readlines()
    if a.limit:
        lines = lines[:a.limit]
    for line in lines:
        r = json.loads(line)
        k = stem(r['file_name'])
        if k not in gt or not r['boxes']:
            continue
        frame = (int(r['frame'][0]), int(r['frame'][1]))
        bb = to_canonical(np.asarray(r['boxes'], np.float64), 'le90')
        ss = np.asarray(r['scores'], np.float64)
        ll = np.asarray(r['labels'], np.int64)
        kp = np.asarray(r['keep'], np.int64)
        if len(kp) == 0:
            continue
        bd = PostNMSBundle(bb, ss, ll, kp, float(r['nms_iou']), frame, 'native')
        sb, ssc, sl = bd.survivors()
        if len(sb) == 0:
            continue
        with torch.no_grad():
            b = voting_coordinates(torch.from_numpy(bd.boxes.astype(np.float32)).to(dev),
                                   torch.from_numpy(bd.scores.astype(np.float32)).to(dev),
                                   torch.from_numpy(bd.labels.astype(np.int64)).to(dev),
                                   torch.from_numpy(bd.keep.astype(np.int64)).to(dev),
                                   -1, float(bd.nms_iou)).cpu().numpy()
        def put(nm, bx):
            arms.setdefault(nm, []).append((k, bx, ssc, sl, frame))
        put('identity', b)
        rgb = np.asarray(Image.open(os.path.join(a.img_dir, r['file_name'])).convert('RGB'))
        t_rgb = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().to(dev) / 255.0
        tb = torch.from_numpy(b.astype(np.float32)).to(dev)
        with torch.no_grad():
            p_ = profiles(t_rgb, tb)
            lg = m.image_head.logits(p_, tb)
            r3 = project(lg, tb)
            x3 = inputs9(features(tb, r3, lg), statistics(lg), m.kind)
            g3, _ = m.policy(x3)
            out = apply_gains_rok(tb, r3, g3).cpu().numpy()
            gc = g3.clone(); gc[:, 1] = 0; gc[:, 2] = 0
            out_c = apply_gains_rok(tb, r3, gc).cpu().numpy()
            sh = torch.sqrt(((r3[:, :2] - tb[:, :2]) ** 2).sum(1) / (tb[:, 2] * tb[:, 3]).clamp_min(1e-6))
            sz = ((r3[:, 2:4] - tb[:, 2:4]).abs() / tb[:, 2:4].clamp_min(1e-6)).mean(1)
            dth = torch.remainder(r3[:, 4] - tb[:, 4] + math.pi / 2, math.pi) - math.pi / 2
            outs = {'rok': out, 'rok_center': out_c}
            for (ts, tz, ta) in mag_gates:
                gm = g3.clone()
                if ts > 0:
                    gm[sh < ts, 0] = 0.0
                if tz > 0:
                    gm[sz < tz, 1] = 0.0
                if ta > 0:
                    gm[dth.abs() < ta, 2] = 0.0
                outs['rok_mg%g_%g_%g' % (ts, tz, ta)] = apply_gains_rok(tb, r3, gm).cpu().numpy()
        for nm, bx in outs.items():
            put(nm, bx)
            for lam in lams:
                put('%s_lam%.2f' % (nm, lam), b + lam * (bx - b))
        # DR/HPR（同类最近 GT）
        gb = gt[k]['rbox']; gl = np.asarray(gt[k].get('labels', []), np.int64)
        if len(gl) != len(gb):
            gl = np.zeros(len(gb), np.int64)
        sl_arr = np.asarray(sl, np.int64)
        ok = np.zeros(len(b), bool); idx = np.full(len(b), -1, np.int64); q0 = np.zeros(len(b))
        for c in np.unique(sl_arr):
            mi = np.where(sl_arr == c)[0]; gi = np.where(gl == c)[0]
            if len(gi) == 0:
                continue
            M = obb_iou_matrix(b[mi], gb[gi])
            idx[mi] = gi[M.argmax(1)]; q0[mi] = M.max(1); ok[mi] = True
        for nm, bx in [('identity', b)] + list(outs.items()):
            q1 = np.zeros(len(b))
            if ok.any():
                q1[ok] = pair_iou(bx[ok], gb[idx[ok]])
            dh.setdefault(nm, []).append(((q1 - q0)[ok], q0[ok]))
        n_used += 1
        if n_used % 300 == 0:
            print('  %d tile' % n_used, flush=True)

    print('[data] 用 %d tile 评测' % n_used, flush=True)
    used = {id_of[x[0]] for v in arms.values() for x in v if x[0] in id_of}
    gt_sub = dict(g)
    gt_sub['images'] = [im for im in g['images'] if int(im['id']) in used]
    gt_sub['annotations'] = [an for an in g['annotations'] if int(an['image_id']) in used]
    gts = os.path.join(a.out, 'gt_subset.json')
    json.dump(gt_sub, open(gts, 'w'))
    rows = []
    for nm, items in arms.items():
        pp = os.path.join(a.out, 'pred_%s.json' % nm.replace('.', 'p'))
        writer.write_coco_results(pp, [(id_of[x[0]], x[1], x[2], np.asarray(x[3], np.int64), x[4])
                                       for x in items if x[0] in id_of], score_thr=a.score_thr)
        r_ = evaluate(gts, pp, score_thr=a.score_thr, verbose=False, multiclass=True)
        pr = dh.get(nm, [])
        dq = np.concatenate([p[0] for p in pr]) if pr else np.zeros(0)
        q_ = np.concatenate([p[1] for p in pr]) if pr else np.zeros(0)
        rows.append(dict(arm=nm, mAP50=r_['mAP50'], mAP75=r_['mAP75'], n_pred=r_['n_pred'],
                         DR=round(float((dq < -0.01).mean()), 4) if len(dq) else None,
                         HPR=round(float((dq[q_ >= 0.85] >= -0.01).mean()), 4) if len(dq) and (q_ >= 0.85).any() else None))
    rows.sort(key=lambda x: -x['mAP50'])
    json.dump(dict(n_tile=n_used, rows=rows), open(os.path.join(a.out, 'summary.json'), 'w'),
              ensure_ascii=False, indent=1)
    print('%-26s %7s %7s %7s %7s' % ('arm', 'mAP50', 'mAP75', 'DR', 'HPR'))
    for r_ in rows:
        print('%-26s %7.4f %7.4f %7s %7s' % (r_['arm'], r_['mAP50'], r_['mAP75'],
              ('%.3f' % r_['DR']) if r_['DR'] is not None else '-',
              ('%.3f' % r_['HPR']) if r_['HPR'] is not None else '-'))


if __name__ == '__main__':
    main()
