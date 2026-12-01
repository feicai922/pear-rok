"""半分割校准：在 val 的 A 半上选"臂"，在 B 半上验收（避免自评自选）。

输入：同一个 val 跑出来的多个臂的 coco_results（pred_*.json）+ gt_subset.json
输出：A 半排名 → 选中的臂在 B 半的表现；以及两半的一致性。

用法：
  python tools/half_split_calibrate.py --dir work_dirs/eval_dota26n_mg --metric mAP75
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, '/data1/wzh26/code_obb')
from eval.obb_ap import evaluate            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--metric', default='mAP75', choices=['mAP50', 'mAP75'])
    ap.add_argument('--score-thr', type=float, default=0.05)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    g = json.load(open(os.path.join(a.dir, 'gt_subset.json')))
    ids = sorted(int(im['id']) for im in g['images'])
    rng = np.random.RandomState(0)
    perm = rng.permutation(ids)
    half = len(perm) // 2
    A, B = set(perm[:half].tolist()), set(perm[half:].tolist())

    def subset(tag, keep):
        p = os.path.join(a.dir, 'gt_%s.json' % tag)
        if not os.path.exists(p):
            d = dict(g)
            d['images'] = [im for im in g['images'] if int(im['id']) in keep]
            d['annotations'] = [an for an in g['annotations'] if int(an['image_id']) in keep]
            json.dump(d, open(p, 'w'))
        return p

    gtA, gtB = subset('halfA', A), subset('halfB', B)
    rows = []
    for pred in sorted(glob.glob(os.path.join(a.dir, 'pred_*.json'))):
        if '.meta.' in pred:
            continue
        name = os.path.basename(pred)[5:-5]
        if 'gt_half' in name:
            continue
        ra = evaluate(gtA, pred, score_thr=a.score_thr, verbose=False, multiclass=True)
        rb = evaluate(gtB, pred, score_thr=a.score_thr, verbose=False, multiclass=True)
        rows.append(dict(arm=name, A=ra[a.metric], B=rb[a.metric],
                         A50=ra['mAP50'], B50=rb['mAP50'], A75=ra['mAP75'], B75=rb['mAP75']))
    rows.sort(key=lambda r: -(r['A'] or 0))
    print('%-30s %8s %8s %8s %8s' % ('arm', 'A(%s)' % a.metric, 'B(%s)' % a.metric, 'A50', 'B50'))
    for r in rows:
        print('%-30s %8.4f %8.4f %8.4f %8.4f' % (r['arm'], r['A'], r['B'], r['A50'], r['B50']))
    best_a = rows[0]
    # B 半上的最好臂
    best_b = max(rows, key=lambda r: r['B'])
    idA = [r for r in rows if r['arm'] == 'identity'][0]
    print('\n[A 半选中] %s → B 半 %s = %.4f（identity 在 B 半 = %.4f，净 %+.4f）' % (
        best_a['arm'], a.metric, best_a['B'], idA['B'], best_a['B'] - idA['B']))
    print('[B 半最优] %s = %.4f' % (best_b['arm'], best_b['B']))
    sel = [r['arm'] for r in rows if r['arm'] in ('identity',)]
    if a.out:
        json.dump(dict(metric=a.metric, rows=rows, picked=best_a['arm'],
                       picked_B=best_a['B'], identity_B=idA['B'], best_B=best_b['arm']), open(a.out, 'w'),
                  ensure_ascii=False, indent=1)
        print('->', a.out)


if __name__ == '__main__':
    main()
