"""mmrotate 1.x 宿主（Oriented R-CNN / R3Det / PKINet 等）输出导出：**捕获原生最终 NMS 记录**。

比 ENR 更干净：这里能拿到真实的 candidate pool + keep + iou_thr，PEAR 的投票与训练标签
都用这份原生记录，不需要外部重建。

做法：monkeypatch `mmrotate.core.multiclass_nms_rotated`，在一次前向里把
(boxes, scores, labels, keep, iou_thr) 存下来，然后写成统一 jsonl：
    {"file_name":..., "frame":[W,H], "nms_iou":0.1,
     "boxes":[[cx,cy,w,h,th],...], "scores":[...], "labels":[...], "keep":[...]}

用法（需要在 PKINet 仓库根 + mmcv1 环境）：
  PYTHONPATH=/data1/wzh26/code/PKINet python tools/mmrotate_dump.py \
      --cfg <config> --ckpt <pth> --img-dir <tiles> --out <dir> --score-thr 0.01
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, '/data1/wzh26/code_obb')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--score-thr', type=float, default=0.01, help='候选池阈值（喂给 PEAR）')
    ap.add_argument('--nms-iou', type=float, default=0.1)
    ap.add_argument('--max-per-img', type=int, default=2000)
    ap.add_argument('--pool-cap', type=int, default=3000, help='每图候选上限（保留 keep）')
    ap.add_argument('--num-classes', type=int, default=15)
    ap.add_argument('--flat', type=int, default=1, help='1=输出扁平候选池（box,class,score），不做 keep 重建')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')

    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmrotate.models import build_detector
    import mmrotate.core as mcore

    cfg = Config.fromfile(a.cfg)
    cfg.model.test_cfg.rcnn.score_thr = a.score_thr
    cfg.model.test_cfg.rcnn.nms.iou_thr = a.nms_iou
    cfg.model.test_cfg.rcnn.max_per_img = a.max_per_img
    if cfg.model.get('test_cfg', {}).get('rpn'):
        cfg.model.test_cfg.rpn.score_thr = min(0.05, a.score_thr)
    model = build_detector(cfg.model)
    load_checkpoint(model, a.ckpt, map_location='cpu')
    model = model.to(dev).eval()
    model.CLASSES = cfg.get('classes', None) or tuple('c%d' % i for i in range(15))

    cap = {}
    orig = mcore.multiclass_nms_rotated

    def patched(*args, **kw):
        """兼容两种签名：legacy (boxes, scores, iou_thr, score_thr, ...) 与
        1.x (boxes, scores, score_thr, nms_cfg, max_num, ...)。"""
        boxes, scores = args[0], args[1]
        score_thr, iou_thr, max_num = None, None, -1
        for v in args[2:]:
            if isinstance(v, (int, float)):
                if score_thr is None:
                    score_thr = float(v)
                else:
                    max_num = int(v)
            elif isinstance(v, dict) or hasattr(v, 'get'):
                try:
                    iou_thr = float(v.get('iou_thr', 0.1))
                except Exception:
                    iou_thr = 0.1
        for k_, v in kw.items():
            if k_ == 'score_thr':
                score_thr = float(v)
            elif k_ == 'iou_thr':
                iou_thr = float(v)
            elif k_ == 'nms_cfg' and hasattr(v, 'get'):
                iou_thr = float(v.get('iou_thr', 0.1))
            elif k_ == 'max_num':
                max_num = int(v)
        res = orig(*args, **kw)
        cap['args'] = dict(boxes=boxes.detach().cpu(), scores=scores.detach().cpu(),
                           iou_thr=float(iou_thr if iou_thr is not None else 0.1),
                           score_thr=float(score_thr if score_thr is not None else 0.0))
        cap['out'] = res
        return res

    # 各模块可能各自 `from ... import multiclass_nms_rotated`，把所有持有该名字的模块都替换
    import sys as _sys
    patched_mods = []
    for mname, mod in list(_sys.modules.items()):
        if mod is not None and getattr(mod, 'multiclass_nms_rotated', None) is not None \
                and 'mmrotate' in mname:
            setattr(mod, 'multiclass_nms_rotated', patched)
            patched_mods.append(mname)
    mcore.multiclass_nms_rotated = patched
    print('[patch] multiclass_nms_rotated in %d modules' % len(patched_mods), flush=True)

    names = sorted(f for f in os.listdir(a.img_dir)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif')))
    if a.limit:
        names = names[:a.limit]
    print('[data] %d tile -> %s' % (len(names), a.out), flush=True)

    fout = open(osp.join(a.out, 'predictions.jsonl'), 'w')
    nbox = 0
    for i, name in enumerate(names):
        im = Image.open(osp.join(a.img_dir, name)).convert('RGB')
        W, H = im.size
        arr = np.asarray(im)[:, :, ::-1].copy()            # BGR，与 mmrotate 一致
        img = torch.from_numpy(arr.transpose(2, 0, 1)).float().to(dev)
        img = img - torch.tensor([123.675, 116.28, 103.53], device=dev)[:, None, None]
        img = img / torch.tensor([58.395, 57.12, 57.375], device=dev)[:, None, None]
        meta = dict(img_shape=(H, W, 3), ori_shape=(H, W, 3),
                    pad_shape=(H, W, 3), scale_factor=(1.0, 1.0, 1.0, 1.0),
                    flip=False, flip_direction=None, filename=name)
        cap.clear()
        with torch.no_grad():
            model(return_loss=False, rescale=True, img=[img[None]], img_metas=[[meta]])
        a_ = cap.get('args')
        if a_ is None:
            continue
        pool = a_['boxes'].numpy().astype(np.float64)
        sc2 = a_['scores'].numpy().astype(np.float64)          # (N,) 或 (N,C)
        if pool.ndim == 2 and pool.shape[1] == 6:
            box5, box_lab = pool[:, :5], pool[:, 5].astype(np.int64)
        else:
            box5, box_lab = pool[:, :5], np.zeros(len(pool), np.int64)

        # 统一成「扁平候选」空间：mmrotate 的 inds 是 n*C+c 的索引
        if sc2.ndim == 2:
            N, C = sc2.shape
            flat = sc2.reshape(-1)
            flat_n = np.repeat(np.arange(N), C)
            flat_c = np.tile(np.arange(C), N)
        else:
            flat = sc2.reshape(-1)
            flat_n = np.arange(len(flat))
            flat_c = box_lab if len(box_lab) == len(flat) else np.zeros(len(flat), np.int64)
        thr = max(a.score_thr, a_['score_thr'] if a_['score_thr'] else 0.0)
        valid = (flat >= thr) & (flat_c < a.num_classes)
        vidx = np.where(valid)[0]                               # 升序，对应 flat 下标
        if len(vidx) == 0:
            continue
        vb = box5[flat_n[vidx]]
        vs = flat[vidx]
        vl = flat_c[vidx].astype(np.int64)
        # 截断到 max_per_img（按分数，保留 keep）
        r = cap['out']
        if isinstance(r, (tuple, list)) and len(r) == 3:
            inds = np.asarray(r[2].detach().cpu() if hasattr(r[2], 'detach') else r[2]).reshape(-1)
            keep = np.searchsorted(vidx, inds.astype(np.int64))
            keep = keep[(keep >= 0) & (keep < len(vidx))]
        else:
            dets = r[0] if isinstance(r, (tuple, list)) else r
            keep = np.arange(len(vidx))[:a.max_per_img]
        if a.pool_cap and len(vidx) > a.pool_cap:
            # 只保留 keep + 分数最高的候选，控制 PEAR 的输入规模
            order = np.argsort(-vs)
            sel = np.zeros(len(vidx), bool)
            sel[keep] = True
            sel[order[:a.pool_cap]] = True
            remap = -np.ones(len(vidx), np.int64)
            remap[sel] = np.arange(int(sel.sum()))
            keep = remap[keep]
            vb, vs, vl = vb[sel], vs[sel], vl[sel]
            keep = keep[keep >= 0]
        boxes, sc, labels, keep = vb, vs, vl, np.asarray(keep, np.int64)
        if a.flat:
            # 扁平模式：每个 (box, class, score>=thr) 一个候选，类别 = 分数列索引（背景列已过滤）
            order = np.argsort(-vs)
            if a.pool_cap and len(order) > a.pool_cap:
                order = order[:a.pool_cap]
            rec = dict(file_name=name, frame=[int(W), int(H)], nms_iou=float(a_['iou_thr']),
                       boxes=[[round(float(v), 3) for v in boxes[i]] for i in order],
                       scores=[round(float(v), 5) for v in sc[order]],
                       labels=[int(v) for v in labels[order]],
                       keep=[])
            nbox += len(order)
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            if (i + 1) % 200 == 0:
                print('  %d/%d  %d 候选' % (i + 1, len(names), nbox), flush=True)
            continue
        if len(keep):
            keep = np.unique(keep[(keep >= 0) & (keep < len(boxes))])
        if a.num_classes and len(labels):
            m_ = labels < a.num_classes
            if not m_.all():
                remap = -np.ones(len(labels), np.int64)
                remap[m_] = np.arange(int(m_.sum()))
                keep = remap[keep]; keep = keep[keep >= 0]
                boxes, sc, labels = boxes[m_], sc[m_], labels[m_]
        rec = dict(file_name=name, frame=[int(W), int(H)], nms_iou=a_['iou_thr'],
                   boxes=[[round(float(v), 3) for v in b] for b in boxes],
                   scores=[round(float(v), 5) for v in sc],
                   labels=[int(v) for v in labels], keep=[int(v) for v in keep])
        nbox += len(boxes)
        fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
        if (i + 1) % 200 == 0:
            print('  %d/%d  %d 候选' % (i + 1, len(names), nbox), flush=True)
    fout.close()
    json.dump(dict(cfg=a.cfg, ckpt=a.ckpt, score_thr=a.score_thr, nms_iou=a.nms_iou,
                   n_tiles=len(names), n_cand=nbox, img_dir=a.img_dir),
              open(osp.join(a.out, 'dump_meta.json'), 'w'), ensure_ascii=False, indent=1)
    print('[done] %d tile / %d 候选 -> %s' % (len(names), nbox, a.out))


if __name__ == '__main__':
    main()
