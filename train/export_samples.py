"""导出精修器训练样本：冻结检测器 → 原生最终 NMS 记录 → 投票参考框 b + GT 匹配。

每个 survivor 存 5 个量（训练时不再需要候选池，b 已按推理时的同一份 voting_coordinates 算好，
保证训练/推理的投票分布逐位一致）：
    b     : 投票后的参考框 (5)  [cx,cy,w,h,theta_rad] canonical le90
    s     : 分数
    l     : 类别
    t     : 匹配到的 GT 框 (5)，未匹配为 null
    iou   : 与匹配 GT 的 IoU
另外存 tile 名、frame、nms_iou，训练时按 tile 读图。

用法（p2pformer 环境，gpu5:0）：
  CUDA_VISIBLE_DEVICES=0 python train/export_samples.py \
      --ann .../instances_train_rbox.json --img-dir .../images/train \
      --out work_dirs/refiner_train --limit 1500 --shard 500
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

REPO = '/data1/wzh26/code/Strip-R-CNN'
sys.path.insert(0, REPO)
sys.path.insert(0, osp.join(REPO, 'configs/allobb'))
sys.path.insert(0, '/data1/wzh26/code_obb')
sys.path.insert(0, '/data1/wzh26/code_obb/module/V9_stats_release')

from contextlib import ExitStack                           # noqa: E402
from mmcv import Config                                    # noqa: E402
from mmcv.runner import load_checkpoint                    # noqa: E402
from mmcv.utils import import_modules_from_strings         # noqa: E402
from mmcv.ops import box_iou_rotated                       # noqa: E402
from mmrotate.models import build_detector                 # noqa: E402
from PIL import Image                                      # noqa: E402

from allobb_infer import build_pipeline, prep               # noqa: E402
from hook.adapters import capture_mmrotate0x               # noqa: E402
from obbdata import reader                                 # noqa: E402
from obbdata.canonical import to_canonical                  # noqa: E402

HEAD_MODULES = ['mmrotate.models.roi_heads.bbox_heads.rotated_bbox_head']


def build(cfg_path, ckpt, score_thr, nms_iou, device):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default=f'{REPO}/configs/allobb/strip_s_allobb_12e_2gpu_gpu5.py')
    ap.add_argument('--ckpt', default=f'{REPO}/work_dirs/allobb_strip_s_12e_2gpu_gpu5/'
                                     'best_mAP_epoch_12.pth')
    ap.add_argument('--ann', default='/data1/wzh26/data/gzda_v3_human_del/annotations/'
                                    'instances_train_rbox.json')
    ap.add_argument('--img-dir', default='/data1/wzh26/data/gzda_v3_human_del/images/train')
    ap.add_argument('--out', default='/data1/wzh26/code_obb/work_dirs/refiner_train')
    ap.add_argument('--limit', type=int, default=1500)
    ap.add_argument('--shuffle', type=int, default=0, help='1=按场景分层随机抽样（避免只覆盖前几个场景）')
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--shard', type=int, default=500)
    ap.add_argument('--score-thr', type=float, default=0.3)
    ap.add_argument('--nms-iou', type=float, default=0.1)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=101)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from eps_refiner_v9.deploy import voting_coordinates
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    cfg, model = build(a.cfg, a.ckpt, a.score_thr, a.nms_iou, dev)
    pipe = build_pipeline(cfg)
    mods = [__import__(m, fromlist=['x']) for m in HEAD_MODULES]
    print('[init] device=%s' % dev, flush=True)

    gt, _ = reader.load_gt_as_file_name(a.ann)
    names = sorted(gt)
    if a.shuffle:
        import random
        rng = random.Random(a.seed)
        # 场景分层随机：按 tile 前缀分组后组内打散，再整体随机
        by_scene = {}
        for n in names:
            by_scene.setdefault(n.rsplit('_tile', 1)[0], []).append(n)
        keys = sorted(by_scene)
        rng.shuffle(keys)
        ordered = []
        while len(ordered) < len(names):
            for k in keys:
                if by_scene[k]:
                    ordered.append(by_scene[k].pop())
        names = ordered
    names = names[a.offset:a.offset + a.limit]
    print('[data] %d tiles (offset %d)' % (len(names), a.offset), flush=True)

    shard_i, fout, n_written, t0 = 0, None, 0, time.time()

    def rotate_shard():
        nonlocal shard_i, fout
        if fout:
            fout.close()
        p = osp.join(a.out, 'shard_%03d.jsonl' % shard_i)
        shard_i += 1
        fout = open(p, 'w')
        return fout

    fout = rotate_shard()
    for i, k in enumerate(names):
        path = osp.join(a.img_dir, k)
        if not osp.exists(path):
            continue
        rgb = np.asarray(Image.open(path).convert('RGB'))
        H, W = rgb.shape[:2]
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        d = prep(bgr, pipe, k)
        img = torch.stack([d['img'][0].data]).to(dev)
        meta = d['img_metas'][0].data
        meta = meta[0] if isinstance(meta, (list, tuple)) else meta
        sink = []
        stack = ExitStack()
        for m in mods:
            stack.enter_context(capture_mmrotate0x(m, frame=(W, H), sink=sink))
        try:
            with torch.no_grad():
                out = model(return_loss=False, rescale=True, img=[img], img_metas=[[meta]])
        finally:
            stack.close()
        bundles = [c for c in sink if c is not None and len(c) > 0]
        if not bundles:
            continue
        bd = bundles[-1]
        with torch.no_grad():
            b = voting_coordinates(
                torch.from_numpy(bd.boxes.astype(np.float32)).to(dev),
                torch.from_numpy(bd.scores.astype(np.float32)).to(dev),
                torch.from_numpy(bd.labels.astype(np.int64)).to(dev),
                torch.from_numpy(bd.keep.astype(np.int64)).to(dev),
                -1, float(bd.nms_iou)).cpu().numpy().astype(np.float64)
        sb, ss, sl = bd.survivors()
        if len(b) != len(sb):
            continue
        g = gt[k]['rbox']
        glab = np.asarray(gt[k].get('labels', []), np.int64)
        if len(glab) != len(g):
            glab = np.zeros(len(g), np.int64)
        # GT 匹配（旋转框 IoU，GPU，**同类**）
        if len(g) and len(b):
            biou = np.zeros(len(b)); best = np.full(len(b), -1)
            for c in np.unique(np.asarray(sl, np.int64)):
                mi = np.where(np.asarray(sl, np.int64) == c)[0]
                gi = np.where(glab == c)[0]
                if len(gi) == 0:
                    continue
                iou = box_iou_rotated(torch.from_numpy(b[mi].astype(np.float32)).to(dev),
                                      torch.from_numpy(g[gi].astype(np.float32)).to(dev)).cpu().numpy()
                biou[mi] = iou.max(1)
                best[mi] = np.where(iou.max(1) >= 0.1, gi[iou.argmax(1)], -1)
        else:
            best = np.full(len(b), -1)
            biou = np.zeros(len(b))
        rec = dict(tile=k, frame=[int(W), int(H)], nms_iou=float(bd.nms_iou),
                   b=[[round(float(v), 3) for v in row] for row in b],
                   s=[round(float(v), 5) for v in ss],
                   l=[int(v) for v in sl],
                   t=[(None if j < 0 else [round(float(v), 3) for v in g[j]]) for j in best],
                   iou=[round(float(v), 4) for v in biou])
        fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
        n_written += 1
        if n_written % a.shard == 0:
            fout = rotate_shard()
        if (i + 1) % 100 == 0:
            print('  %d/%d  %.0fs  已写 %d tile' % (i + 1, len(names), time.time() - t0, n_written),
                  flush=True)
    fout.close()
    meta = dict(n_tiles=n_written, offset=a.offset, limit=a.limit, score_thr=a.score_thr,
                nms_iou=a.nms_iou, ckpt=a.ckpt, cfg=a.cfg, ann=a.ann, img_dir=a.img_dir,
                shards=shard_i)
    json.dump(meta, open(osp.join(a.out, 'export_meta.json'), 'w'), ensure_ascii=False, indent=1)
    print('[done] %d tile / %d shard -> %s  (%.0fs)' % (n_written, shard_i, a.out, time.time() - t0))


if __name__ == '__main__':
    main()
