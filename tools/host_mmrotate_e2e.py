"""真实宿主端到端：Strip R-CNN（mmrotate 0.3.4，CPU）上捕获原生最终 NMS 记录 → 插 V9 → 量 AP。

不需要 GPU：p2pformer 环境带 mmcv 1.7.2（CPU 旋转算子可用）。
用法（必须用该环境的解释器）：
  /home/wzh26/anaconda3/envs/p2pformer/bin/python tools/host_mmrotate_e2e.py --n 20
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import sys
import time

import numpy as np
import torch
from PIL import Image

REPO = '/data1/wzh26/code/Strip-R-CNN'
sys.path.insert(0, REPO)
sys.path.insert(0, osp.join(REPO, 'configs/allobb'))
sys.path.insert(0, '/data1/wzh26/code_obb')

from mmcv import Config                                    # noqa: E402
from mmcv.runner import load_checkpoint                    # noqa: E402
from mmcv.utils import import_modules_from_strings         # noqa: E402
from mmrotate.models import build_detector                 # noqa: E402

from contextlib import ExitStack                            # noqa: E402
from allobb_infer import build_pipeline, prep               # noqa: E402
from hook.adapters import capture_mmrotate0x               # noqa: E402
from hook.bundle import assert_consistent                  # noqa: E402
from hook.v9_insert import V9Inserter, SafetyPolicy        # noqa: E402
from hook.v9_knobs import stage1, stage2                   # noqa: E402
from obbdata import reader                                 # noqa: E402
from eval.simple_ap import ap_at as _ap, best_iou as _best   # noqa: E402
from obbdata.canonical import obb_iou_matrix, to_canonical  # noqa: E402

GT = '/data1/wzh26/data/gzda_v3_human_del/annotations/instances_test_rbox.json'
IMGD = '/data1/wzh26/data/gzda_v3_human_del/images/test/%s'


def img_of(name, img_dir=None):
    if img_dir:
        base = os.path.splitext(name)[0]
        for ext in ('.tif', '.jpg'):
            q = os.path.join(img_dir, base + ext)
            if os.path.exists(q):
                return np.asarray(Image.open(q).convert('RGB'))
    return np.asarray(Image.open(IMGD % name).convert('RGB'))

# mmrotate 0.x 里两个 head 都在模块级 import 了 multiclass_nms_rotated，逐个打补丁
HEAD_MODULES = [
    'mmrotate.models.roi_heads.bbox_heads.rotated_bbox_head',
    'mmrotate.models.dense_heads.rotated_anchor_head',
]


def build_cpu(cfg_path, ckpt, score_thr, nms_iou, device='cpu'):
    cfg = Config.fromfile(cfg_path)
    if cfg.get('custom_imports'):
        import_modules_from_strings(**cfg.custom_imports)
    model = build_detector(cfg.model)
    load_checkpoint(model, ckpt, map_location='cpu', strict=False)
    model.CLASSES = ('building',)
    model.test_cfg.rcnn.score_thr = score_thr
    model.test_cfg.rpn.score_thr = min(0.05, score_thr)
    model.test_cfg.rcnn.nms.iou_thr = float(nms_iou)
    return cfg, model.to(device).eval()


def metas_of(d):
    x = d['img_metas'][0].data
    return x[0] if isinstance(x, (list, tuple)) else x


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default=f'{REPO}/configs/allobb/strip_s_allobb_12e_2gpu_gpu5.py')
    ap.add_argument('--ckpt', default=f'{REPO}/work_dirs/allobb_strip_s_12e_2gpu_gpu5/'
                                     'best_mAP_epoch_12.pth')
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--score-thr', type=float, default=0.3)
    ap.add_argument('--nms-iou', type=float, default=0.1)
    ap.add_argument('--lams', default='0,0.25,0.5,1.0')
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--refiner-ckpt', default=None, help='自定义精修器权重（训练产物）')
    ap.add_argument('--ann', default=GT)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--img-dir', default=None)
    ap.add_argument('--sample', default='split', choices=['split', 'first'])
    ap.add_argument('--out', default='/data1/wzh26/code_obb/work_dirs/host_mmrotate')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    t0 = time.time()
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    cfg, model = build_cpu(a.cfg, a.ckpt, a.score_thr, a.nms_iou, dev)
    pipe = build_pipeline(cfg)
    print('[init] model+ckpt %.1fs' % (time.time() - t0), flush=True)

    global MODULES
    MODULES = []
    for m in HEAD_MODULES:
        try:
            MODULES.append(__import__(m, fromlist=['x']))
        except Exception as e:                                  # noqa: BLE001
            print('[warn] head module %s 不可用: %s' % (m, e), flush=True)
    gt, _ = reader.load_gt_as_file_name(a.ann)
    names = sorted(gt)
    # 用固定步长采样，覆盖不同场景（GT 索引与 tile 名都是场景聚簇的）
    if a.sample == 'split' and a.n < len(names):
        step = max(len(names) // a.n, 1)
        names = names[::step][:a.n]
    else:
        names = names[:a.n]
    if not a.img_dir:
        names = [k for k in names if os.path.exists(IMGD % k)]
    print('[data] %d tiles' % len(names), flush=True)

    ins = V9Inserter(a.seed, device=str(dev), fast=False, policy=SafetyPolicy(mode='off'),
                     checkpoint=a.refiner_ckpt)
    lams = [float(x) for x in a.lams.split(',')]
    res = {('lam%.2f' % l): dict(dets={}, iou=[]) for l in lams}
    res['host'] = dict(dets={}, iou=[])
    res['vote'] = dict(dets={}, iou=[])
    cap_stats, t_inf, t_ref = [], 0.0, 0.0

    for i, k in enumerate(names):
        rgb = img_of(k, a.img_dir)
        H, W = rgb.shape[:2]
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        d = prep(bgr, pipe, k)
        img = torch.stack([d['img'][0].data]).to(dev)
        meta = metas_of(d)
        t1 = time.time()
        sink = []
        stack = ExitStack()
        opened = 0
        for m in MODULES:
            stack.enter_context(capture_mmrotate0x(m, frame=(W, H), sink=sink))
            opened += 1
        try:
            out = model(return_loss=False, rescale=True, img=[img], img_metas=[[meta]])
        finally:
            stack.close()
        t_inf += time.time() - t1
        bundles = [c for c in sink if c is not None and len(c) > 0]
        if not bundles:
            print('  [warn] %s 未捕获到 NMS 调用' % k, flush=True)
            continue
        bundle = bundles[-1]
        host = out[0]
        if isinstance(host, dict):
            host = host['bbox_results']
        host = np.asarray(host[0], np.float64).reshape(-1, 6)
        g = gt[k]['rbox']

        # 对齐校验：bundle.survivors 必须等于宿主最终输出
        sb, ss, sl = bundle.survivors()
        try:
            assert_consistent(bundle, host[:, :5], host[:, 5],
                              np.zeros(len(host), np.int64), atol=5e-2)
            aligned = True
        except AssertionError as e:
            aligned = False
            cap_stats.append(dict(tile=k, aligned=False, msg=str(e)[:160],
                                  n_bundle=len(sb), n_host=len(host)))
        res['host']['dets'][k] = host
        res['host']['iou'] += list(_best(host[:, :5], g))

        t2 = time.time()
        st = stage1(ins, bundle, rgb)
        t_ref += time.time() - t2
        vb = stage2(st, lam=0.0)
        res['vote']['dets'][k] = np.concatenate([vb, ss[:, None]], 1)
        res['vote']['iou'] += list(_best(vb, g))
        for l in lams:
            bx = stage2(st, lam=l, anchor=sb)
            res['lam%.2f' % l]['dets'][k] = np.concatenate([bx, ss[:, None]], 1)
            res['lam%.2f' % l]['iou'] += list(_best(bx, g))
        if aligned:
            cap_stats.append(dict(tile=k, aligned=True, n_cand=len(bundle.boxes),
                                  n_keep=len(bundle.keep), n_host=len(host)))
        if (i + 1) % 5 == 0:
            print('  %d/%d  inf %.1fs  refine %.1fs' % (i + 1, len(names), t_inf, t_ref), flush=True)

    gt_sub = {k: gt[k]['rbox'] for k in res['host']['dets']}
    rows = []
    for tag in ['host', 'vote'] + ['lam%.2f' % l for l in lams]:
        if not res[tag]['dets']:
            continue
        x = np.asarray(res[tag]['iou'], np.float64)
        base = np.asarray(res['host']['iou'], np.float64)
        rows.append(dict(arm=tag, n=len(x), iou_mean=round(float(x.mean()), 4),
                         d_vs_host=round(float(x.mean() - base.mean()), 4),
                         ap50=round(_ap(gt_sub, res[tag]['dets'], 0.5), 4),
                         ap75=round(_ap(gt_sub, res[tag]['dets'], 0.75), 4)))
    summary = dict(n_images=len(res['host']['dets']), cfg=a.cfg, ckpt=a.ckpt,
                   score_thr=a.score_thr, nms_iou=a.nms_iou, seed=a.seed,
                   sec_infer=round(t_inf, 1), sec_refine=round(t_ref, 1),
                   align=dict(ok=sum(1 for c in cap_stats if c.get('aligned')),
                              bad=[c for c in cap_stats if not c.get('aligned')][:5]),
                   cand_per_tile=round(float(np.mean([c.get('n_cand', 0) for c in cap_stats
                                                     if c.get('aligned')])), 1) if cap_stats else None,
                   keep_per_tile=round(float(np.mean([c.get('n_keep', 0) for c in cap_stats
                                                     if c.get('aligned')])), 1) if cap_stats else None,
                   rows=rows)
    json.dump(summary, open(osp.join(a.out, 'e2e.json'), 'w'), ensure_ascii=False, indent=1)
    # 落盘每臂的框，供 λ 标定协议复用
    try:
        from obbdata.writer import write_canonical_npz
        for tag in [t for t in ['host', 'vote'] + ['lam%.2f' % l for l in lams] if res[t]['dets']]:
            items = []
            for k, det in res[tag]['dets'].items():
                items.append((k, k, np.asarray(det[:, :5], np.float64), np.asarray(det[:, 5], np.float64),
                              np.zeros(len(det), np.int64), (1024, 1024)))
            write_canonical_npz(osp.join(a.out, 'arm_%s.npz' % tag), items)
        print('[save] 每臂框已落盘 %s/arm_*.npz' % a.out, flush=True)
    except Exception as e:                                      # noqa: BLE001
        print('[warn] 落盘失败: %s' % e, flush=True)
    print('\n%-10s %6s %8s %10s %8s %8s' % ('arm', 'n', 'iou', 'd_vs_host', 'AP50', 'AP75'))
    for r in rows:
        print('%-10s %6d %8.4f %10.4f %8.4f %8.4f' % (r['arm'], r['n'], r['iou_mean'],
                                                      r['d_vs_host'], r['ap50'], r['ap75']))
    print('\nalign %s/%s, 候选/tile %s, keep/tile %s, 推理 %.1fs, 精修 %.1fs'
          % (summary['align']['ok'], summary['n_images'], summary['cand_per_tile'],
             summary['keep_per_tile'], summary['sec_infer'], summary['sec_refine']))


def _has(mod):
    try:
        __import__(mod, fromlist=['x'])
        return True
    except Exception:
        return False




if __name__ == '__main__':
    main()
