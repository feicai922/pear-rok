"""从 mmrotate 宿主的**原生 NMS 记录**导出 PEAR 训练样本（投票用真实 keep，不用 ENR）。

输入：tools/mmrotate_dump.py 产出的 predictions.jsonl（含 boxes/scores/labels/keep/nms_iou）
输出：与 export_samples*.py 完全同构的 shard（b/s/l/t/iou）。

用法：
  python train/export_samples_mmrotate_native.py --pred <dump>/predictions.jsonl \
      --ann <gt_rbox.json> --out work_dirs/refiner_orcnn_train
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
from eps_refiner_v9.deploy import voting_coordinates      # noqa: E402
from hook.bundle import PostNMSBundle                     # noqa: E402
from obbdata import reader                                # noqa: E402
from obbdata.canonical import to_canonical                # noqa: E402


def stem(x):
    return os.path.splitext(os.path.basename(str(x)))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--ann', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=500)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)

    gt_raw, _ = reader.load_gt_as_file_name(a.ann)
    gt = {stem(k): v for k, v in gt_raw.items()}
    shard_i, fout, n = 0, None, 0

    def rotate():
        nonlocal shard_i, fout
        if fout:
            fout.close()
        fout = open(os.path.join(a.out, 'shard_%03d.jsonl' % shard_i), 'w')
        shard_i += 1
        return fout

    fout = rotate()
    for i, line in enumerate(open(a.pred)):
        r = json.loads(line)
        k = stem(r['file_name'])
        if k not in gt or not r['boxes']:
            continue
        bb = to_canonical(np.asarray(r['boxes'], np.float64), 'le90')
        ss = np.asarray(r['scores'], np.float64)
        ll = np.asarray(r['labels'], np.int64)
        kp = np.asarray(r['keep'], np.int64)
        if len(kp) == 0:
            continue
        bd = PostNMSBundle(bb, ss, ll, kp, float(r['nms_iou']), tuple(r['frame']), 'native')
        with torch.no_grad():
            b = voting_coordinates(
                torch.from_numpy(bd.boxes.astype(np.float32)).to(dev),
                torch.from_numpy(bd.scores.astype(np.float32)).to(dev),
                torch.from_numpy(bd.labels.astype(np.int64)).to(dev),
                torch.from_numpy(bd.keep.astype(np.int64)).to(dev),
                -1, float(bd.nms_iou)).cpu().numpy().astype(np.float64)
        sb, ssc, sl = bd.survivors()
        if len(b) != len(sb):
            continue
        g = gt[k]['rbox']
        glab = np.asarray(gt[k].get('labels', []), np.int64)
        if len(glab) != len(g):
            glab = np.zeros(len(g), np.int64)
        best = np.full(len(b), -1)
        biou = np.zeros(len(b))
        if len(g) and len(b):
            from mmcv.ops import box_iou_rotated
            for c in np.unique(np.asarray(sl, np.int64)):
                mi = np.where(np.asarray(sl, np.int64) == c)[0]
                gi = np.where(glab == c)[0]
                if len(gi) == 0:
                    continue
                iou = box_iou_rotated(torch.from_numpy(b[mi].astype(np.float32)),
                                      torch.from_numpy(g[gi].astype(np.float32))).numpy()
                biou[mi] = iou.max(1)
                best[mi] = np.where(iou.max(1) >= 0.1, gi[iou.argmax(1)], -1)
        rec = dict(tile=r['file_name'], frame=[int(r['frame'][0]), int(r['frame'][1])],
                   nms_iou=float(r['nms_iou']),
                   b=[[round(float(v), 3) for v in row] for row in b],
                   s=[round(float(v), 5) for v in ssc], l=[int(v) for v in sl],
                   t=[(None if j < 0 else [round(float(v), 3) for v in g[j]]) for j in best],
                   iou=[round(float(v), 4) for v in biou])
        fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
        n += 1
        if n % a.shard == 0:
            fout = rotate()
        if (i + 1) % 500 == 0:
            print('  %d 行, 写 %d tile' % (i + 1, n), flush=True)
    fout.close()
    json.dump(dict(n_tiles=n, pred=a.pred, ann=a.ann, shards=shard_i, source='native_keep'),
              open(os.path.join(a.out, 'export_meta.json'), 'w'), ensure_ascii=False, indent=1)
    print('[done] %d tile / %d shard -> %s' % (n, shard_i, a.out))


if __name__ == '__main__':
    main()
