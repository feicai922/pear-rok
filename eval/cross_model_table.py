"""跨模型同口径表：所有可用预测产物 × 各自正确的 GT × 显式 score_thr，一个尺子量完。

输出的表里强制包含（rule-24 §8）：GT 路径、GT sha1、图数、GT 实例数、预测框数、score_thr、ckpt/来源。
用法: python eval/cross_model_table.py [--thr 0.3] [--jobs 4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.obb_ap import evaluate                                  # noqa: E402

B = '/data1/wzh26/vectorllm_v3_obb/output'
GT_V3 = '/data1/wzh26/data/gzda_v3_human_del/coco/instances_test.json'
GT_V0 = '/data1/wzh26/data/gzda_v0/coco_label/annotations/instances_test.json'
GT_R400 = f'{B}/rank400/ann400.json'

# (arm, gt, pred, score_thr)
ARMS = [
    ('gzda_v3: Strip-R-CNN 12e', GT_V3, f'{B}/std_gzda3test/ours_12e_ep12/predictions.jsonl', 0.3),
    ('gzda_v3: YOLO26n-OBB ep60', GT_V3, f'{B}/std_gzda3test/yolo26n_obb_ep60/predictions.jsonl', 0.3),
    ('gzda_v3: YOLO26n-OBB @0.001', GT_V3, f'{B}/std_gzda3test/yolo26n_obb_ep60/predictions.jsonl', 0.001),
    ('gzda_v0: Strip-R-CNN 12e', GT_V0, f'{B}/infer_gzda_12e_ep12_full/predictions.jsonl', 0.3),
    ('gzda_v0: YOLO26n-OBB', GT_V0, f'{B}/infer_gzda_yolo26n_obb/predictions.jsonl', 0.3),
    ('gzda_v0: YOLO26n-OBB ep60', GT_V0, f'{B}/infer_gzda_yolo26n_obb_ep60/predictions.jsonl', 0.3),
    ('gzda_v0: YOLO26n-OBB ep60 @0.001', GT_V0, f'{B}/infer_gzda_yolo26n_obb_ep60/predictions.jsonl', 0.001),
    ('gzda_v0: allobb 36e sub30k_scene', GT_V0, f'{B}/allobb_infer_gzda_v0_test/predictions.jsonl', 0.3),
    ('rank400: mix_full12e_ep12', GT_R400, f'{B}/rank400/mix_full12e_ep12/predictions.jsonl', 0.3),
    ('rank400: mix_full12e_ep12_lo', GT_R400, f'{B}/rank400/mix_full12e_ep12_lo/predictions.jsonl', 0.3),
    ('rank400: mix_bysrc', GT_R400, f'{B}/rank400/mix_bysrc/predictions.jsonl', 0.3),
    ('rank400: gzda_only', GT_R400, f'{B}/rank400/gzda_only/predictions.jsonl', 0.3),
    ('rank400: gzda_only_scene', GT_R400, f'{B}/rank400/gzda_only_scene/predictions.jsonl', 0.3),
    ('rank400: mix30k', GT_R400, f'{B}/rank400/mix30k/predictions.jsonl', 0.3),
    ('rank400: yolo26n_obb', GT_R400, f'{B}/rank400/yolo26n_obb/predictions.jsonl', 0.3),
    ('rank400: yolo26n_obb_ep60', GT_R400, f'{B}/rank400/yolo26n_obb_ep60/predictions.jsonl', 0.3),
]


def _one(args):
    arm, gt, pred, thr = args
    if not os.path.exists(pred):
        return dict(arm=arm, error='missing pred')
    try:
        r = evaluate(gt, pred, score_thr=thr, iou_mode='obb', verbose=False)
    except Exception as e:                                        # noqa: BLE001
        return dict(arm=arm, error='%s: %s' % (type(e).__name__, e))
    r['arm'] = arm
    from obbdata.writer import file_sha1
    r['gt_key'] = file_sha1(gt)
    r.pop('meta', None)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--out', default='/data1/wzh26/code_obb/work_dirs/eval/cross_model_table.json')
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        rows = list(ex.map(_one, ARMS))
    json.dump(rows, open(a.out, 'w'), ensure_ascii=False, indent=1)

    hdr = ('| arm | GT | 图数 | GT框 | 预测框 | thr | AP50 | AP75 | mAP@[.5:.95] |')
    sep = '|---|---|---|---|---|---|---|---|---|'
    lines = [hdr, sep]
    for r in rows:
        if r.get('error'):
            lines.append('| %s | - | - | - | - | - | - | - | ERROR: %s |' % (r['arm'], r['error'][:40]))
            continue
        gtname = 'v3' if 'coco/instances_test' in r['gt'] else ('v0' if 'gzda_v0' in r['gt'] else 'rank400')
        lines.append('| %s | %s(%s) | %d | %d | %d | %.3g | **%.4f** | %.4f | %.4f |' % (
            r['arm'], gtname, r['gt_key'], r['n_common_images'], r['n_gt'], r['n_pred'],
            r['score_thr'], r['AP50'], r['AP75'], r['mAP_50_95']))
    md = '\n'.join(lines)
    open(a.out.replace('.json', '.md'), 'w').write(md + '\n')
    print(md)
    print('\n->', a.out)


if __name__ == '__main__':
    main()
