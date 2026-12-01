"""从「检测器 jsonl 全量输出」导出精修器样本（不需要再跑检测器）。

流程：jsonl 候选池 → ENR(同类硬 NMS, group_iou) 得到 keep → voting_coordinates 得投票框 b
      → 与 GT 匹配 → 写 shard（字段与 export_samples.py 完全一致，训练脚本可直接用）。
适用：ultralytics / DETR 这类无 NMS 或拿不到内部 keep 的宿主。
用法：
  python train/export_samples_from_jsonl.py --pred <dump>/predictions.jsonl \
      --ann <gt_rbox.json> --out work_dirs/refiner_yolo_train --group-iou 0.1
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, '/data1/wzh26/code_obb')
sys.path.insert(0, '/data1/wzh26/code_obb/module/V9_stats_release')
from eps_refiner_v9.deploy import voting_coordinates        # noqa: E402
from hook.adapters import enr_from_ultralytics              # noqa: E402
from obbdata import reader                                  # noqa: E402
from obbdata.canonical import to_canonical                   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--ann', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--group-iou', type=float, default=0.1)
    ap.add_argument('--pool-thr', type=float, default=0.01)
    ap.add_argument('--max-num', type=int, default=100)
    ap.add_argument('--shard', type=int, default=500)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)

    gt_raw, _ = reader.load_gt_as_file_name(a.ann)
    def stem(x):
        return os.path.splitext(os.path.basename(str(x)))[0]
    gt = {stem(k): v for k, v in gt_raw.items()}
    ds = reader.load(a.pred)
    print('[data] 预测 %d 图, GT %d 图' % (len(ds['items']), len(gt)), flush=True)

    shard_i, fout, n_written = 0, None, 0

    def rotate():
        nonlocal shard_i, fout
        if fout:
            fout.close()
        fout = open(os.path.join(a.out, 'shard_%s%03d.jsonl' % (a.tag, shard_i)), 'w')
        shard_i += 1
        return fout

    fout = rotate()
    items = ds['items'][a.start: (a.start + a.limit) if a.limit else None]
    for i, it in enumerate(items):
        k = it['key']
        if stem(k) not in gt or len(it['rbox']) == 0:
            continue
        W, H = (it['W'] or 1024), (it['H'] or 1024)
        lbl = np.asarray(it['labels'], np.float64).reshape(-1)
        if len(lbl) != len(it['scores']):        # 读不到类别时退化为单类
            lbl = np.zeros(len(it['scores']))
        d7 = np.concatenate([to_canonical(it['rbox'], 'le90'), it['scores'][:, None],
                             lbl[:, None]], 1)
        bd = enr_from_ultralytics(d7, frame=(W, H), group_iou=a.group_iou,
                                  score_thr=a.pool_thr, max_num=a.max_num)
        if len(bd) == 0:
            continue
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
        g = gt[stem(k)]['rbox']
        glab = np.asarray(gt[stem(k)].get('labels', []), np.int64)
        if len(glab) != len(g):                      # 没有类别信息 → 退化为全类匹配
            glab = np.zeros(len(g), np.int64)
        if len(g) and len(b):
            from mmcv.ops import box_iou_rotated
            # **同类匹配**：每个 survivor 只和同类别 GT 算 IoU（DOTA 15 类必须）
            biou = np.zeros(len(b)); best = np.full(len(b), -1)
            for c in np.unique(np.asarray(sl, np.int64)):
                mi = np.where(np.asarray(sl, np.int64) == c)[0]
                gi = np.where(glab == c)[0]
                if len(gi) == 0:
                    continue
                iou = box_iou_rotated(torch.from_numpy(b[mi].astype(np.float32)),
                                      torch.from_numpy(g[gi].astype(np.float32))).numpy()
                biou[mi] = iou.max(1)
                best[mi] = np.where(iou.max(1) >= 0.1, gi[iou.argmax(1)], -1)
        else:
            best = np.full(len(b), -1)
            biou = np.zeros(len(b))
        rec = dict(tile=k, frame=[int(W), int(H)], nms_iou=float(bd.nms_iou),
                   b=[[round(float(v), 3) for v in row] for row in b],
                   s=[round(float(v), 5) for v in ss], l=[int(v) for v in sl],
                   t=[(None if j < 0 else [round(float(v), 3) for v in g[j]]) for j in best],
                   iou=[round(float(v), 4) for v in biou])
        fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
        n_written += 1
        if n_written % a.shard == 0:
            fout = rotate()
        if (i + 1) % 500 == 0:
            print('  %d/%d  写 %d tile' % (i + 1, len(ds['items']), n_written), flush=True)
    fout.close()
    json.dump(dict(n_tiles=n_written, pred=a.pred, ann=a.ann, group_iou=a.group_iou,
                   pool_thr=a.pool_thr, max_num=a.max_num, shards=shard_i),
              open(os.path.join(a.out, 'export_meta.json'), 'w'), ensure_ascii=False, indent=1)
    print('[done] %d tile / %d shard -> %s' % (n_written, shard_i, a.out))


if __name__ == '__main__':
    main()
