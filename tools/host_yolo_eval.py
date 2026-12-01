"""YOLO/DETR 这类无内部 NMS 的宿主上，评"精修器各臂"的多类 mAP（DOTA / gzda 通用）。

输入：`tools/yolo_dump.py` 导出的预测 jsonl（低阈值全量池）
流程：候选池 → ENR(同类硬 NMS) → 各臂（identity / vote / V9-2维 / V9-3维 / λ 扫描）
      → 写 coco_results（rbox5 + class_id + score）→ eval/obb_ap.evaluate（多类 mAP）
另报 DR / HPR（相对投票框的逐框收益，用最近 GT 匹配）。

用法：
  python tools/host_yolo_eval.py --pred work_dirs/yolo_val_dump/predictions.jsonl \
      --ann .../instances_val_rbox.json --img-dir /tmp/gzda_val_jpg400 \
      --ckpt3 work_dirs/refiner_ckpt/g3_s3000.pth --lams 0.25,0.5,1.0 --out work_dirs/eval_yolo_gzda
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

from eps_refiner_v9 import V9Refiner                                # noqa: E402
from eps_refiner_v9.refiner import profiles, project                # noqa: E402
from eps_refiner_v9.policy9 import statistics, inputs9              # noqa: E402
from eps_refiner_v9.evidence8 import features, apply_gains          # noqa: E402
from train.gains3 import V9Refiner3, apply_gains3                   # noqa: E402
from hook.adapters import enr_from_ultralytics                      # noqa: E402
from obbdata import reader, writer                                  # noqa: E402
from obbdata.canonical import to_canonical, obb_iou_matrix          # noqa: E402
from eval.obb_ap import evaluate                                    # noqa: E402


def stem(x):
    return os.path.splitext(os.path.basename(str(x)))[0]


def img_of(img_dir, name, frame):
    for ext in ('.jpg', '.png', '.tif', ''):
        p = os.path.join(img_dir, stem(name) + ext)
        if os.path.exists(p):
            return np.asarray(Image.open(p).convert('RGB'))
    raise FileNotFoundError(os.path.join(img_dir, name))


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
    ap.add_argument('--ckpt2', default='/data1/wzh26/code_obb/work_dirs/refiner_ckpt/full_s2000.pth')
    ap.add_argument('--ckpt3', default='/data1/wzh26/code_obb/work_dirs/refiner_ckpt/g3_s3000.pth')
    ap.add_argument('--lams', default='0.25,0.5,1.0')
    ap.add_argument('--pool-thr', type=float, default=0.01)
    ap.add_argument('--group-iou', type=float, default=0.1)
    ap.add_argument('--max-num', type=int, default=100)
    ap.add_argument('--side-gates', default='', help='RoK-SG：短边小于 τ 像素时冻结尺寸分量，逗号分隔')
    ap.add_argument('--mag-gates', default='',
                    help='RoK-MG：按读出幅度门控，格式 "shift,size,angle;shift,size,angle;..."')
    ap.add_argument('--score-thr', type=float, default=0.3)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)

    gt_raw, _ = reader.load_gt_as_file_name(a.ann)
    gt = {stem(k): v for k, v in gt_raw.items()}
    # 文件名 -> COCO image_id（供 write_coco_results / evaluate 的 join 用）
    _g = json.load(open(a.ann))
    id_of = {stem(im.get('file_name', im.get('filename', ''))): int(im['id']) for im in _g['images']}
    ds = reader.load(a.pred)

    m2 = m3 = None
    if a.ckpt2 and os.path.exists(a.ckpt2):
        m2 = V9Refiner(fast=False).to(dev).eval()
        m2.load_state_dict(torch.load(a.ckpt2, map_location='cpu', weights_only=True), strict=True)
    if a.ckpt3 and os.path.exists(a.ckpt3):
        m3 = V9Refiner3().to(dev).eval()
        m3.load_state_dict(torch.load(a.ckpt3, map_location='cpu', weights_only=True), strict=True)

    lams = [float(x) for x in a.lams.split(',') if x.strip()]
    side_gates = [float(x) for x in a.side_gates.split(',') if x.strip()]
    mag_gates = []
    for spec in a.mag_gates.split(';'):
        spec = spec.strip()
        if spec:
            mag_gates.append(tuple(float(v) for v in spec.split(',')))
    arms = {}
    dh = {}
    n_used = 0
    for it in ds['items']:
        k = stem(it['key'])
        if k not in gt or len(it['rbox']) == 0:
            continue
        frame = (int(it['W'] or 1024), int(it['H'] or 1024))
        d7 = np.concatenate([to_canonical(it['rbox'], 'le90'), it['scores'][:, None],
                             np.asarray(it['labels'], np.float64)[:, None]], 1)
        bd = enr_from_ultralytics(d7, frame=frame, group_iou=a.group_iou,
                                  score_thr=a.pool_thr, max_num=a.max_num)
        if len(bd) == 0:
            continue
        sb, ss, sl = bd.survivors()
        if len(sb) == 0:
            continue
        from eps_refiner_v9.deploy import voting_coordinates
        with torch.no_grad():
            b = voting_coordinates(
                torch.from_numpy(bd.boxes.astype(np.float32)).to(dev),
                torch.from_numpy(bd.scores.astype(np.float32)).to(dev),
                torch.from_numpy(bd.labels.astype(np.int64)).to(dev),
                torch.from_numpy(bd.keep.astype(np.int64)).to(dev),
                -1, float(bd.nms_iou)).cpu().numpy()

        def put(name, boxes):
            arms.setdefault(name, []).append((k, boxes, ss, sl, frame))

        put('identity', b)
        rgb = img_of(a.img_dir, it['key'], frame)
        t_rgb = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().to(dev) / 255.0
        tb = torch.from_numpy(b.astype(np.float32)).to(dev)
        outs = {}
        with torch.no_grad():
            p = profiles(t_rgb, tb)
            if m2 is not None:
                lg = m2.image_head.logits(p, tb)
                r2 = project(lg, tb)
                x2 = inputs9(features(tb, r2, lg), statistics(lg), 'stats')
                outs['pear2'] = apply_gains(tb, r2, m2.policy(x2)).cpu().numpy()
            if m3 is not None:
                lg3 = m3.image_head.logits(p, tb)
                r3 = project(lg3, tb)
                x3 = inputs9(features(tb, r3, lg3), statistics(lg3), 'stats')
                g3, _ = m3.policy(x3)
                outs['rok'] = apply_gains3(tb, r3, g3).cpu().numpy()
                g3c = g3.clone(); g3c[:, 1] = 0; g3c[:, 2] = 0
                outs['rok_center'] = apply_gains3(tb, r3, g3c).cpu().numpy()
                # RoK-SG：短边 < τ 的目标冻结尺寸分量（小目标边界证据不可靠）
                short = np.minimum(b[:, 2], b[:, 3])
                # RoK-MG：读出幅度超过阈值才采纳该分量（门控按"证据强度"而非"目标尺寸"）
                if mag_gates:
                    import math as _m
                    sh = torch.sqrt(((r3[:, :2] - tb[:, :2]) ** 2).sum(1)
                                    / (tb[:, 2] * tb[:, 3]).clamp_min(1e-6))
                    sz = ((r3[:, 2:4] - tb[:, 2:4]).abs() / tb[:, 2:4].clamp_min(1e-6)).mean(1)
                    dth = torch.remainder(r3[:, 4] - tb[:, 4] + _m.pi / 2, _m.pi) - _m.pi / 2
                    an = dth.abs()
                    for (ts, tz, ta) in mag_gates:
                        gm = g3.clone()
                        if ts > 0:
                            gm[sh < ts, 0] = 0.0
                        if tz > 0:
                            gm[sz < tz, 1] = 0.0
                        if ta > 0:
                            gm[an < ta, 2] = 0.0
                        outs['rok_mg%g_%g_%g' % (ts, tz, ta)] = apply_gains3(tb, r3, gm).cpu().numpy()
                for tau in side_gates:
                    small = torch.from_numpy((short < tau)).to(g3.device)
                    for comp, name in ((1, 'rok_sg%g'), (0, 'rok_sgc%g'),
                                       (2, 'rok_sgt%g'), (None, 'rok_sga%g')):
                        gs = g3.clone()
                        if comp is None:
                            gs[small] = 0.0
                        else:
                            gs[small, comp] = 0.0
                        outs[name % tau] = apply_gains3(tb, r3, gs).cpu().numpy()
        for nm, bb in outs.items():
            put(nm, bb)
            for lam in lams:
                put('%s_lam%.2f' % (nm, lam), b + lam * (bb - b))
        # DR/HPR（用投票框的最近 GT）
        g = gt[k]['rbox']
        glab = np.asarray(gt[k].get('labels', []), np.int64)
        if len(glab) != len(g):
            glab = np.zeros(len(g), np.int64)
        if len(g):
            # 同类最近 GT（多类时必须）
            ok = np.zeros(len(b), bool)
            idx = np.full(len(b), -1, np.int64)
            q0 = np.zeros(len(b))
            sl_arr = np.asarray(sl, np.int64)
            for c in np.unique(sl_arr):
                mi = np.where(sl_arr == c)[0]
                gi = np.where(glab == c)[0]
                if len(gi) == 0:
                    continue
                M = obb_iou_matrix(b[mi], g[gi])
                idx[mi] = gi[M.argmax(1)]
                q0[mi] = M.max(1)
                ok[mi] = True
            for nm, bb in [('identity', b)] + list(outs.items()):
                q1 = np.zeros(len(b))
                if ok.any():
                    q1[ok] = pair_iou(bb[ok], g[idx[ok]])
                dh.setdefault(nm, []).append(((q1 - q0)[ok], q0[ok]))
        n_used += 1
        if n_used % 200 == 0:
            print('  %d tile' % n_used, flush=True)

    print('[data] 用 %d 个 tile 评测' % n_used, flush=True)
    # 关键：GT 必须只包含"实际跑了预测的那些图"，否则召回被整个 val 稀释（AP 会塌到 0.04）
    used_ids = set()
    for items in arms.values():
        for it in items:
            if it[0] in id_of:
                used_ids.add(id_of[it[0]])
    gt_sub = dict(_g)
    gt_sub['images'] = [im for im in _g['images'] if int(im['id']) in used_ids]
    gt_sub['annotations'] = [a for a in _g['annotations'] if int(a['image_id']) in used_ids]
    gt_sub_path = os.path.join(a.out, 'gt_subset.json')
    json.dump(gt_sub, open(gt_sub_path, 'w'))
    print('[data] GT 子集: %d 图 / %d 框' % (len(gt_sub['images']), len(gt_sub['annotations'])), flush=True)
    rows = []
    for name, items in arms.items():
        pred_path = os.path.join(a.out, 'pred_%s.json' % name.replace('.', 'p'))
        writer.write_coco_results(pred_path,
                                  [(id_of[x[0]], x[1], x[2], np.asarray(x[3], np.int64), x[4])
                                   for x in items if x[0] in id_of],
                                  score_thr=a.score_thr)
        r = evaluate(gt_sub_path, pred_path, score_thr=a.score_thr, verbose=False, multiclass=True)
        pr = dh.get(name, [])
        if pr:
            dq = np.concatenate([p[0] for p in pr])
            q0 = np.concatenate([p[1] for p in pr])
        else:
            dq = np.zeros(0); q0 = np.zeros(0)
        rows.append(dict(arm=name, mAP=r.get('mAP'), mAP50=r.get('mAP50'), mAP75=r.get('mAP75'),
                         n_pred=r.get('n_pred'), n_classes=r.get('n_classes'),
                         DR=round(float((dq < -0.01).mean()), 4) if len(dq) else None,
                         HPR=round(float((dq[q0 >= 0.85] >= -0.01).mean()), 4) if (q0 >= 0.85).any() else None,
                         dq=round(float(dq.mean()), 4) if len(dq) else None))
    rows.sort(key=lambda x: -(x['mAP50'] or 0))
    json.dump(dict(n_tile=n_used, rows=rows), open(os.path.join(a.out, 'summary.json'), 'w'),
              ensure_ascii=False, indent=1)
    print('%-24s %7s %7s %7s %7s %6s %6s' % ('arm', 'mAP50', 'mAP75', 'DR', 'HPR', 'dqm', 'box'))
    for r in rows:
        print('%-24s %7s %7s %7s %7s %7s %6s' % (
            r['arm'], r['mAP50'], r['mAP75'], r['DR'], r['HPR'], r['dq'], r['n_pred']))
    print('->', os.path.join(a.out, 'summary.json'))


if __name__ == '__main__':
    main()
