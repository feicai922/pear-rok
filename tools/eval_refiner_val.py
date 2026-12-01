"""在 val split 上评精修器（复用导出的 b/s/t，不用再跑检测器）。

臂：identity(=b，投票框) / 原 2 维 V9 / 三分量 V9 / 各自 λ 收缩 / 只改中心
指标：AP50 / AP75 / AP90（旋转框 IoU，单类）+ DR（退化率）+ HPR（高质量保持率）
DR  = P(Δq < -0.01)，Δq = IoU(out,GT_best) − IoU(b,GT_best)
HPR = P(Δq >= -0.01 | IoU(b,GT) >= 0.85)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, '/data1/wzh26/code_obb')
sys.path.insert(0, '/data1/wzh26/code_obb/module/V9_stats_release')

from eps_refiner_v9 import V9Refiner                                  # noqa: E402
from eps_refiner_v9.refiner import profiles, project                  # noqa: E402
from eps_refiner_v9.policy9 import statistics, inputs9                # noqa: E402
from eps_refiner_v9.evidence8 import features, apply_gains            # noqa: E402
from train.gains3 import V9Refiner3, apply_gains3                     # noqa: E402
from train.dataset import img_path                                    # noqa: E402
from obbdata import reader                                            # noqa: E402
from obbdata.canonical import obb_iou_matrix                          # noqa: E402
from eval.simple_ap import ap_at                                      # noqa: E402

VAL_DIR = '/data1/wzh26/data/gzda_v3_human_del/images/val'
GT_VAL = '/data1/wzh26/data/gzda_v3_human_del/annotations/instances_val_rbox.json'


def pair_iou(a, b):
    a = np.asarray(a, np.float64).reshape(-1, 5)
    b = np.asarray(b, np.float64).reshape(-1, 5)
    if len(a) == 0:
        return np.zeros(0)
    return np.diag(obb_iou_matrix(a, b))


def load_recs(d):
    out = []
    for f in sorted(glob.glob(os.path.join(d, 'shard_*.jsonl'))):
        for line in open(f):
            out.append(json.loads(line))
    return out


def run_arms(recs, ckpt2, ckpt3, lams, device):
    dev = torch.device(device)
    m2 = V9Refiner(fast=False).to(dev).eval()
    m2.load_state_dict(torch.load(ckpt2, map_location='cpu', weights_only=True), strict=True)
    m3 = V9Refiner3().to(dev).eval()
    m3.load_state_dict(torch.load(ckpt3, map_location='cpu', weights_only=True), strict=True)

    arms = {}
    def put(name, tile, boxes, scores):
        arms.setdefault(name, {})[tile] = np.concatenate(
            [np.asarray(boxes, np.float64).reshape(-1, 5), np.asarray(scores, np.float64)[:, None]], 1)

    for r in recs:
        b = np.asarray(r['b'], np.float64)
        s = np.asarray(r['s'], np.float64)
        rgb = np.asarray(Image.open(img_path(r['tile'], ((VAL_DIR, '.tif'),))).convert('RGB'))
        t_rgb = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().to(dev) / 255.0
        tb = torch.from_numpy(b.astype(np.float32)).to(dev)
        put('identity', r['tile'], b, s)
        with torch.no_grad():
            p = profiles(t_rgb, tb)
            lg = m2.image_head.logits(p, tb)
            r2 = project(lg, tb)
            x2 = inputs9(features(tb, r2, lg), statistics(lg), 'stats')
            out2 = apply_gains(tb, r2, m2.policy(x2)).cpu().numpy()

            lg3 = m3.image_head.logits(p, tb)
            r3 = project(lg3, tb)
            x3 = inputs9(features(tb, r3, lg3), statistics(lg3), 'stats')
            g3, _ = m3.policy(x3)
            out3 = apply_gains3(tb, r3, g3).cpu().numpy()
            g3c = g3.clone(); g3c[:, 1] = 0; g3c[:, 2] = 0
            out3c = apply_gains3(tb, r3, g3c).cpu().numpy()
        put('v9_2dim', r['tile'], out2, s)
        put('v9_3dim', r['tile'], out3, s)
        put('v9_3dim_centeronly', r['tile'], out3c, s)
        for lam in lams:
            put('v9_3dim_lam%.2f' % lam, r['tile'], b + lam * (out3 - b), s)
    # 用导出里记录的 b 与匹配 GT 算 DR/HPR（只统计有匹配的框）
    return arms


def dr_hpr(recs, arms):
    out = {}
    for name, dets in arms.items():
        dq, q0 = [], []
        for r in recs:
            if r['tile'] not in dets:
                continue
            d = dets[r['tile']]
            for k, tv in enumerate(r['t']):
                if tv is None:
                    continue
                t = np.asarray(tv, np.float64)[None]
                # 找到同分数同顺序的框（det 与 b 一一对应）
                if k >= len(d):
                    break
                q_out = pair_iou(d[k:k + 1, :5], t)[0]
                q_b = r['iou'][k]
                dq.append(q_out - q_b)
                q0.append(q_b)
        dq = np.asarray(dq); q0 = np.asarray(q0)
        out[name] = dict(n=int(len(dq)),
                         DR=round(float((dq < -0.01).mean()), 4),
                         HPR=round(float((dq[q0 >= 0.85] >= -0.01).mean()), 4) if (q0 >= 0.85).any() else None,
                         dq_mean=round(float(dq.mean()), 4),
                         frac_better=round(float((dq > 0).mean()), 4))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--val-dir', default='/data1/wzh26/code_obb/work_dirs/refiner_val')
    ap.add_argument('--ckpt2', default='/data1/wzh26/code_obb/work_dirs/refiner_ckpt/full_s2000.pth')
    ap.add_argument('--ckpt3', default='/data1/wzh26/code_obb/work_dirs/refiner_ckpt/g3_s3000.pth')
    ap.add_argument('--lams', default='0.25,0.5,1.0')
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', default='/data1/wzh26/code_obb/work_dirs/probe_utility/val_refiner.json')
    a = ap.parse_args()
    lams = [float(x) for x in a.lams.split(',')]
    recs = load_recs(a.val_dir)
    arms = run_arms(recs, a.ckpt2, a.ckpt3, lams, a.device)

    gt, _ = reader.load_gt_as_file_name(GT_VAL)
    gt_sub = {k: gt[k]['rbox'] for k in arms['identity'] if k in gt}
    dh = dr_hpr(recs, arms)
    rows = []
    for name, dets in arms.items():
        rows.append(dict(arm=name, n_tile=len(dets),
                         boxes=int(sum(len(v) for v in dets.values())),
                         AP50=round(ap_at(gt_sub, dets, 0.50), 4),
                         AP75=round(ap_at(gt_sub, dets, 0.75), 4),
                         AP90=round(ap_at(gt_sub, dets, 0.90), 4),
                         **{k: v for k, v in dh[name].items()}))
    rows.sort(key=lambda r: -r['AP75'])
    json.dump(dict(n_tiles=len(gt_sub), rows=rows), open(a.out, 'w'), ensure_ascii=False, indent=1)
    print('%-22s %6s %7s %7s %7s %7s %7s %7s' % ('arm', 'box', 'AP50', 'AP75', 'AP90', 'DR', 'HPR', 'dqm'))
    for r in rows:
        print('%-22s %6d %7.4f %7.4f %7.4f %7.3f %7s %7.4f' % (
            r['arm'], r['boxes'], r['AP50'], r['AP75'], r['AP90'], r['DR'],
            ('%.3f' % r['HPR']) if r['HPR'] is not None else '-', r['dq_mean']))
    print('->', a.out)


if __name__ == '__main__':
    main()
