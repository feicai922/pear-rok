"""用 ultralytics YOLO-OBB 在指定 tile 目录上推理，落成统一 jsonl（供精修器训练/评测用）。

轻量 baseline 的第一步：把检测器自己的输出（conf 低阈值全量）导出，后续
train/export_samples_from_jsonl.py 再用 ENR 重建 keep + 投票 + 匹配 GT。
用法（yolo 环境，gpu）：
  CUDA_VISIBLE_DEVICES=0 python tools/yolo_dump.py --weights <best.pt> \
      --ann <instances_train_rbox.json> --img-dir <images/train> --out <dir> --conf 0.01
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, '/data1/wzh26/code_obb')
from obbdata import reader                                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='/data1/wzh26/code/yolo26_obb_gzda/runs/'
                                        'yolo26n_obb_gzda_v3_human_del_100e_ddp/weights/best.pt')
    ap.add_argument('--ann', default='/data1/wzh26/data/gzda_v3_human_del/annotations/'
                                    'instances_train_rbox.json')
    ap.add_argument('--img-dir', default='/data1/wzh26/data/gzda_v3_human_del_jpg/images/train')
    ap.add_argument('--out', required=True)
    ap.add_argument('--conf', type=float, default=0.01)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--shuffle', type=int, default=1)
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--device', default='0')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from ultralytics import YOLO
    model = YOLO(a.weights)
    names = sorted(os.listdir(a.img_dir))
    names = [n for n in names if n.lower().endswith(('.jpg', '.png', '.tif'))]
    if a.shuffle:
        import random
        random.Random(a.seed).shuffle(names)
    if a.limit:
        names = names[:a.limit]
    print('[data] %d 张 tile' % len(names), flush=True)

    out = open(os.path.join(a.out, 'predictions.jsonl'), 'w')
    n_box = 0
    for i in range(0, len(names), a.batch):
        chunk = names[i:i + a.batch]
        pairs = [(c, os.path.join(a.img_dir, c)) for c in chunk]
        pairs = [(c, pp) for c, pp in pairs if os.path.exists(pp)]   # 跳过还没拷到本地的
        if not pairs:
            continue
        chunk = [c for c, _ in pairs]
        paths = [pp for _, pp in pairs]
        res = model.predict(paths, imgsz=a.imgsz, conf=a.conf, iou=0.7, max_det=300,
                            device=a.device, verbose=False, batch=len(paths))
        for name, r in zip(chunk, res):
            obb = r.obb
            recs = []
            if obb is not None and len(obb) > 0:
                d = obb.data.cpu().numpy()          # (N,7) cx,cy,w,h,theta,conf,cls
                for row in d:
                    recs.append(dict(rbox=[round(float(v), 4) for v in row[:5]],
                                     score=round(float(row[5]), 5),
                                     class_id=int(row[6])))
                recs.sort(key=lambda x: -x['score'])
                n_box += len(recs)
            out.write(json.dumps(dict(file_name=name, frame=list(r.orig_shape[::-1]),
                                      predictions=recs), ensure_ascii=False) + '\n')
        if (i // a.batch + 1) % 20 == 0:
            print('  %d/%d  %d 框' % (min(i + a.batch, len(names)), len(names), n_box), flush=True)
    out.close()
    json.dump(dict(weights=a.weights, conf=a.conf, imgsz=a.imgsz, n_tiles=len(names), n_box=n_box,
                   img_dir=a.img_dir, ann=a.ann, shuffle=a.shuffle, seed=a.seed),
              open(os.path.join(a.out, 'dump_meta.json'), 'w'), ensure_ascii=False, indent=1)
    print('[done] %d tile / %d 框 -> %s' % (len(names), n_box, a.out))


if __name__ == '__main__':
    main()
