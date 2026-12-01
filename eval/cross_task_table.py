"""跨任务同口径表：检测（OBB）/ 分割（mask）/ 场景分类，三张表同一份 provenance。

要点（这是"跨任务统一"必须承认的边界）：
  1. 检测 AP 与分割 AP 用的是**两套匹配**（旋转框 IoU vs 掩膜 IoU），不可同列比较；
  2. 只用框的方法能拿到的 segm AP 有**硬上界**：把 GT 的 rbox 当预测去算 mask AP 就是该上界
     （因为 GT rbox 与 GT 多边形本身 IoU 中位只有 0.83，见 audit/REPORT_json_consistency.md §2.1）；
  3. 各任务的 tile 覆盖不同（OBB 2066 / p2pformer 2018 / 场景分类 2399@v0），必须显式对齐后再比。

用法:
  python eval/cross_task_table.py            # 全部
  python eval/cross_task_table.py --skip-ap  # 只跑 mask/分类（省时间）
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, '/data1/wzh26/code_obb')
from obbdata import reader, writer                                  # noqa: E402
from obbdata.canonical import polys, to_canonical                   # noqa: E402
from eval.obb_ap import evaluate                                    # noqa: E402

B = '/data1/wzh26/vectorllm_v3_obb/output'
GT_V3 = '/data1/wzh26/data/gzda_v3_human_del/coco/instances_test.json'
GT_V3_RBOX = '/data1/wzh26/data/gzda_v3_human_del/annotations/instances_test_rbox.json'
GT_V0 = '/data1/wzh26/data/gzda_v0/coco_label/annotations/instances_test.json'
P2PF = '/data1/wzh26/data/gzda_v3_eval/p2pformer_segm.json'
OBB_OURS = f'{B}/std_gzda3test/ours_12e_ep12/predictions.jsonl'
OBB_YOLO = f'{B}/std_gzda3test/yolo26n_obb_ep60/predictions.jsonl'
SCENE = f'{B}/allobb_infer_gzda_v0_test/predictions.jsonl'
OUT = '/data1/wzh26/code_obb/work_dirs/eval'


def mask_ap(gt_path, dt_list_or_path, tag):
    """pycocotools segm AP（dt 必须是 COCO results 列表；也接受文件路径）。"""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib
    import io
    gt = COCO(gt_path)
    dt = dt_list_or_path if isinstance(dt_list_or_path, list) else json.load(open(dt_list_or_path))
    if not dt:
        return {'AP': None, 'n_dt': 0}
    with contextlib.redirect_stdout(io.StringIO()):
        d = gt.loadRes(dt)
        ev = COCOeval(gt, d, 'segm')
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return dict(AP=round(float(ev.stats[0]), 4), AP50=round(float(ev.stats[1]), 4),
                AP75=round(float(ev.stats[2]), 4), AR100=round(float(ev.stats[8]), 4),
                n_dt=len(dt), n_img_dt=len(set(int(x['image_id']) for x in dt)), tag=tag)


def ceiling_from_gt_boxes(gt_rbox_path, out_path):
    """把 GT 的旋转框当预测（score=1）算 mask AP —— 任何"只出框"方法的分割上界。"""
    ds = reader.load(gt_rbox_path)
    id_map = {}
    for it in ds['items']:
        id_map[it['file_name']] = it
    gt = json.load(open(GT_V3))
    name2id = {im['file_name']: im['id'] for im in gt['images']}
    out = []
    for fn, it in id_map.items():
        if fn not in name2id or len(it['rbox']) == 0:
            continue
        pl = polys(it['rbox'], ndigits=2)
        for k in range(len(it['rbox'])):
            out.append(dict(image_id=name2id[fn], category_id=1, score=1.0,
                            segmentation=[pl[k].reshape(-1).tolist()],
                            bbox=[float(pl[k][:, 0].min()), float(pl[k][:, 1].min()),
                                  float(pl[k][:, 0].max() - pl[k][:, 0].min()),
                                  float(pl[k][:, 1].max() - pl[k][:, 1].min())],
                            area=float(it['rbox'][k][2] * it['rbox'][k][3])))
    json.dump(out, open(out_path, 'w'))
    return out


def scene_metrics(path, thr=0.5, pos_min=3):
    """tile 级场景分类指标（house 规则：pos ≥3 实例 / neg 0 实例 / 1~2 忽略）。"""
    gt, _ = reader.load_gt_as_file_name(GT_V0)
    probs, labels = [], []
    for line in open(path):
        d = json.loads(line)
        p = d.get('scene_prob_det_scene')
        if p is None:
            continue
        n = d.get('n_gt', 0)
        if n >= pos_min:
            y = 1
        elif n == 0:
            y = 0
        else:
            continue
        probs.append(float(p)); labels.append(y)
    if not probs:
        return None
    p = np.asarray(probs); y = np.asarray(labels)
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return dict(n=len(y), pos=int(y.sum()), neg=int((1 - y).sum()), thr=thr,
                acc=round((tp + tn) / len(y), 4), precision=round(prec, 4),
                recall=round(rec, 4), f1=round(2 * prec * rec / max(prec + rec, 1e-9), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}
    t0 = __import__('time').time()

    # ---------- 任务 1：OBB 检测 ----------
    print('[1/3] OBB 检测 ...', flush=True)
    det = {}
    for tag, pred in (('Strip-R-CNN 12e', OBB_OURS), ('YOLO26n-OBB ep60', OBB_YOLO)):
        r = evaluate(GT_V3, pred, score_thr=0.3, verbose=False)
        det[tag] = dict(AP50=r['AP50'], AP75=r['AP75'], AP=r['mAP_50_95'],
                        n_pred=r['n_pred'], n_img=r['n_common_images'], gt=GT_V3)
        print('   %-18s AP50 %.4f AP75 %.4f (n_pred %d)' % (tag, r['AP50'], r['AP75'], r['n_pred']),
              flush=True)

    # ---------- 任务 2：分割 ----------
    print('[2/3] 分割（mask AP）...', flush=True)
    seg = {}
    p2 = json.load(open(P2PF))
    for i, d in enumerate(p2):
        d['image_id'] = int(d['image_id'])
    seg['P2PFormer'] = mask_ap(GT_V3, p2, 'p2pformer_segm')
    print('   P2PFormer        AP %.4f AP50 %.4f AP75 %.4f (n_dt %d, 图 %d)'
          % (seg['P2PFormer']['AP'], seg['P2PFormer']['AP50'], seg['P2PFormer']['AP75'],
             seg['P2PFormer']['n_dt'], seg['P2PFormer']['n_img_dt']), flush=True)
    ceil_path = os.path.join(a.out, 'gt_boxes_as_pred_segm.json')
    ceil = ceiling_from_gt_boxes(GT_V3_RBOX, ceil_path)
    seg['上界：GT 框→掩膜'] = mask_ap(GT_V3, ceil, 'gt_box_ceiling')
    print('   GT 框→掩膜上界   AP %.4f AP50 %.4f AP75 %.4f'
          % (seg['上界：GT 框→掩膜']['AP'], seg['上界：GT 框→掩膜']['AP50'],
             seg['上界：GT 框→掩膜']['AP75']), flush=True)

    # ---------- 任务 3：场景分类 ----------
    print('[3/3] 场景分类 ...', flush=True)
    cls = scene_metrics(SCENE)
    print('   scene head       acc %.4f P %.4f R %.4f F1 %.4f (n=%d)'
          % (cls['acc'], cls['precision'], cls['recall'], cls['f1'], cls['n']), flush=True)

    res = dict(det=det, seg=seg, cls=cls, elapsed=round(__import__('time').time() - t0, 1))
    json.dump(res, open(os.path.join(a.out, 'cross_task_table.json'), 'w'), ensure_ascii=False, indent=1)

    md = ['| 任务 | 臂 | 指标 | 值 | GT | 覆盖 |', '|---|---|---|---|---|---|']
    for k, v in det.items():
        md.append('| OBB 检测 | %s | AP50 / AP75 / mAP | **%.4f** / %.4f / %.4f | v3 coco | %d 图 / %d 框 |'
                  % (k, v['AP50'], v['AP75'], v['AP'], v['n_img'], v['n_pred']))
    for k, v in seg.items():
        md.append('| 分割(掩膜) | %s | AP / AP50 / AP75 | **%.4f** / %.4f / %.4f | v3 coco | %d 图 / %d 框 |'
                  % (k, v['AP'], v['AP50'], v['AP75'], v['n_img_dt'], v['n_dt']))
    if cls:
        md.append('| 场景分类 | Strip-R-CNN scene head | acc / F1 | **%.4f** / %.4f | v0 规则(≥3正/0负) | %d tile |'
                  % (cls['acc'], cls['f1'], cls['n']))
    open(os.path.join(a.out, 'cross_task_table.md'), 'w').write('\n'.join(md) + '\n')
    print('\n' + '\n'.join(md))
    print('\n->', os.path.join(a.out, 'cross_task_table.json'))


if __name__ == '__main__':
    main()
