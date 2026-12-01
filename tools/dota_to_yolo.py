"""把已经切好的 DOTA 目录转成 ultralytics YOLO-OBB 数据集（images/{split} + labels/{split} + data.yaml）。

用法：
  python tools/dota_to_yolo.py --prepared /data1/wzh26/data/DOTA_v1_prepared \
      --root /data1/wzh26/data/DOTA_v1_yolo
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import sys

import numpy as np
import yaml

sys.path.insert(0, '/data1/wzh26/code_obb')
from tools.dota_prepare import DOTA_CLASSES, read_label        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prepared', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--splits', default='train val')
    ap.add_argument('--tile', type=int, default=1024)
    a = ap.parse_args()
    for sp in a.splits.split():
        src_i = osp.join(a.prepared, sp, 'images')
        src_l = osp.join(a.prepared, sp, 'labelTxt')
        if not (osp.isdir(src_i) and osp.isdir(src_l)):
            print('[skip]', sp)
            continue
        di = osp.join(a.root, 'images', sp)
        dl = osp.join(a.root, 'labels', sp)
        os.makedirs(di, exist_ok=True)
        os.makedirs(dl, exist_ok=True)
        n_img = n_lab = n_box = 0
        for f in sorted(os.listdir(src_l)):
            stem = osp.splitext(f)[0]
            lines = []
            for poly, cls, diff in read_label(osp.join(src_l, f)):
                if diff == 1:
                    continue
                q = poly.reshape(-1) / a.tile
                if q.min() < -1e-6 or q.max() > 1 + 1e-6:
                    continue
                lines.append('%d ' % DOTA_CLASSES.index(cls) + ' '.join('%.6f' % v for v in q))
            if not lines:
                continue
            # 找对应图片
            img = None
            for ext in ('.jpg', '.png', '.tif'):
                if osp.exists(osp.join(src_i, stem + ext)):
                    img = stem + ext
                    break
            if img is None:
                continue
            open(osp.join(dl, stem + '.txt'), 'w').write('\n'.join(lines) + '\n')
            n_lab += 1
            n_box += len(lines)
            dst = osp.join(di, img)
            if not osp.exists(dst):
                os.symlink(osp.join(src_i, img), dst)
            n_img += 1
        print('[%s] %d 图 / %d 标签 / %d 框 -> %s' % (sp, n_img, n_lab, n_box, di))
    yml = dict(path=osp.abspath(a.root), train='images/train', val='images/val',
               names={i: c for i, c in enumerate(DOTA_CLASSES)})
    yaml.safe_dump(yml, open(osp.join(a.root, 'data.yaml'), 'w'), allow_unicode=True)
    print('[done] data.yaml ->', osp.join(a.root, 'data.yaml'))


if __name__ == '__main__':
    main()
