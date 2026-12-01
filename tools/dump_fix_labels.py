"""修正 mmrotate dump 的类别索引：scores 含背景列时，真实类 = label − 1（丢弃背景）。

原地重写 jsonl（boxes/scores/labels/keep 同步过滤与重映射）。
用法：python tools/dump_fix_labels.py --pred <dump>/predictions.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--offset', type=int, default=1, help='真实类 = label - offset；label<offset 丢弃')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    src = a.pred
    dst = a.out or (src + '.fixed')
    n = kept_tot = 0
    with open(src) as f, open(dst, 'w') as o:
        for line in f:
            r = json.loads(line)
            if r['boxes']:
                lab = np.asarray(r['labels'], np.int64)
                kp = np.asarray(r['keep'], np.int64)
                keep_mask = lab >= a.offset
                remap = -np.ones(len(lab), np.int64)
                remap[keep_mask] = np.arange(int(keep_mask.sum()))
                new_keep = remap[kp]
                new_keep = new_keep[new_keep >= 0]
                r['boxes'] = [b for b, m in zip(r['boxes'], keep_mask) if m]
                r['scores'] = [s for s, m in zip(r['scores'], keep_mask) if m]
                r['labels'] = [int(v) - a.offset for v, m in zip(lab, keep_mask) if m]
                r['keep'] = [int(v) for v in new_keep]
                kept_tot += len(new_keep)
            o.write(json.dumps(r, ensure_ascii=False) + '\n')
            n += 1
    print('[done] %d tile, 保留 keep %d -> %s' % (n, kept_tot, dst))
    if not a.out:
        os.replace(dst, src)


if __name__ == '__main__':
    main()
