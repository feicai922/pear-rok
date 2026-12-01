"""隔离测试：同一份预测，只改 image_id 的编号命名空间，AP 会差多少。

正确臂：image_id = v3 coco GT 的编号（1..2066 连续）
错误臂：image_id = v3 annotations GT 的编号（1..2399 带 333 个空洞，来自 v0 的编号）
两份 GT 的图集合与标注逐项相同，只有编号不同 -> 差异完全来自命名空间错配（且不报错）。
用法: python audit/id_namespace_ap_cost.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, '/data1/wzh26/code_obb')
from obbdata import reader, writer              # noqa: E402
from eval.obb_ap import evaluate                # noqa: E402

B = '/data1/wzh26/vectorllm_v3_obb/output'
PRED = f'{B}/std_gzda3test/ours_12e_ep12/predictions.jsonl'
GT_COCO = '/data1/wzh26/data/gzda_v3_human_del/coco/instances_test.json'
GT_ANN = '/data1/wzh26/data/gzda_v3_human_del/annotations/instances_test.json'
OUT = '/data1/wzh26/code_obb/work_dirs/namespace'


def main():
    os.makedirs(OUT, exist_ok=True)
    id_coco = {im['file_name']: im['id'] for im in json.load(open(GT_COCO))['images']}
    id_ann = {im['file_name']: im['id'] for im in json.load(open(GT_ANN))['images']}
    n_diff = sum(1 for f in id_coco if id_coco[f] != id_ann.get(f, -1))
    print('两份 GT 的 tile 集合相同（%d），但 %d 张（%.1f%%）的 image_id 编号不同'
          % (len(id_coco), n_diff, 100.0 * n_diff / len(id_coco)))

    ds = reader.load(PRED)
    boxes_by_fn = {it['key']: it for it in ds['items']}

    def build(idmap, path):
        items = []
        for fn, it in boxes_by_fn.items():
            if fn not in idmap:
                continue
            items.append((idmap[fn], it['rbox'], it['scores'],
                          np.zeros(len(it['rbox']), np.int64), (it['W'], it['H'])))
        writer.write_coco_results(path, items, score_thr=0.3, gt_path=GT_COCO, cat_map={0: 1})
        return len(items)

    n1 = build(id_coco, f'{OUT}/pred_correct_ids.json')
    n2 = build(id_ann, f'{OUT}/pred_legacy_ids.json')
    print('写出 %d 图 -> correct_ids / legacy_ids' % n1)

    r1 = evaluate(GT_COCO, f'{OUT}/pred_correct_ids.json', score_thr=0.3, verbose=False)
    r2 = evaluate(GT_COCO, f'{OUT}/pred_legacy_ids.json', score_thr=0.3, verbose=False)
    print('\n正确编号  : AP50 %.4f  AP75 %.4f  mAP@[.5:.95] %.4f  (联合命中图 %d/%d)'
          % (r1['AP50'], r1['AP75'], r1['mAP_50_95'], r1['n_common_images'], r1['n_gt_images']))
    print('错误编号  : AP50 %.4f  AP75 %.4f  mAP@[.5:.95] %.4f  (联合命中图 %d/%d)'
          % (r2['AP50'], r2['AP75'], r2['mAP_50_95'], r2['n_common_images'], r2['n_gt_images']))
    print('差值      : AP50 %+.4f  AP75 %+.4f  mAP %+.4f  <-- 全程无报错'
          % (r2['AP50'] - r1['AP50'], r2['AP75'] - r1['AP75'], r2['mAP_50_95'] - r1['mAP_50_95']))
    json.dump(dict(n_diff_ids=n_diff, correct=r1, legacy=r2),
              open(f'{OUT}/result.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
