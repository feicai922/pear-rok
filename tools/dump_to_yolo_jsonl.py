"""把 mmrotate 的扁平候选池 dump 转成 yolo 风格 jsonl（rbox/score/class_id），
之后就能复用已经验证过的 ENR 路径（export_samples_from_jsonl / host_yolo_eval）。

背景列处理：若 scores 含背景列（C == num_classes+1），class = c-1，c=0 丢弃。
用法：python tools/dump_to_yolo_jsonl.py --pred <dump>/predictions.jsonl --out <dir> --num-classes 15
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
    ap.add_argument('--out', required=True)
    ap.add_argument('--num-classes', type=int, default=15)
    ap.add_argument('--score-thr', type=float, default=0.01)
    ap.add_argument('--perm', default='0,3,8,6,10,9,1,4,5,2,13,12,7,14,11',
                    help='mmrotate CLASSES 顺序 -> 官方 DOTA 顺序的映射；类别数之外的列（背景）丢弃')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    n_t = n_b = 0
    with open(os.path.join(a.out, 'predictions.jsonl'), 'w') as o:
        for line in open(a.pred):
            r = json.loads(line)
            if not r['boxes']:
                continue
            b = np.asarray(r['boxes'], np.float64)
            s = np.asarray(r['scores'], np.float64)
            l = np.asarray(r['labels'], np.int64)
            perm = [int(v) for v in a.perm.split(',')]
            m = s >= a.score_thr
            b, s, l = b[m], s[m], l[m]
            keep_m = l < len(perm)                      # 背景列（>=15）丢弃
            b, s, l = b[keep_m], s[keep_m], l[keep_m]
            l = np.array([perm[int(v)] for v in l], np.int64) if len(l) else l
            if len(b) == 0:
                continue
            preds = [dict(rbox=[round(float(v), 4) for v in b[i]], score=round(float(s[i]), 5),
                          class_id=int(l[i])) for i in range(len(b))]
            preds.sort(key=lambda x: -x['score'])
            o.write(json.dumps(dict(file_name=r['file_name'], frame=r['frame'],
                                    predictions=preds), ensure_ascii=False) + '\n')
            n_t += 1
            n_b += len(preds)
    print('[done] %d tile / %d 候选 -> %s' % (n_t, n_b, a.out))


if __name__ == '__main__':
    main()
