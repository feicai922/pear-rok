"""OBB 后处理统一入口（一个模块 + 一个策略 的可执行形态）。

子命令
  audit      诊断一个预测文件：格式/约定/阈值/id 命名空间/内部自洽（对应 CONTRACT.md §4 的校验门）
  normalize  任意格式 -> canonical -> 落盘 ours_jsonl + coco_results + .meta.json（带 provenance）
  apply      在候选池上重建原生 NMS 记录 -> 投票/λ 精修 -> 落盘（宿主内部一行不改）
  calibrate  给定多臂 npz 目录，用预注册规则 + 配对 bootstrap 决定"插不插、插哪个臂"

例子
  PY=/home/wzh26/anaconda3/envs/openmmlab/bin/python
  $PY obb_postnms.py audit     --pred <任意 predictions.jsonl> --gt <GT.json>
  $PY obb_postnms.py normalize --pred <...> --gt <GT.json> --out work_dirs/norm --thr 0.3
  $PY obb_postnms.py apply     --pred <...> --images <tile 图目录> --gt <GT.json> --arm vote
  $PY obb_postnms.py calibrate --dir work_dirs/host_detr_n80 --iou 0.75
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _img_path(dirpath, key):
    p = os.path.join(dirpath, key)
    if os.path.exists(p):
        return p
    base, _ = os.path.splitext(key)
    for ext in ('.jpg', '.png', '.tif', '.tiff'):
        q = os.path.join(dirpath, base + ext)
        if os.path.exists(q):
            return q
    raise FileNotFoundError('找不到 %s 的图像（试过 %s）' % (key, dirpath))


def _load_gt(path):
    from obbdata import reader
    gt, meta = reader.load_gt_as_file_name(path)
    return gt, meta


def cmd_audit(a):
    from obbdata import reader
    from hook.bundle import PostNMSBundle
    from obbdata.canonical import to_canonical
    ds = reader.load(a.pred)
    gt, _ = _load_gt(a.gt) if a.gt else ({}, {})
    issues = []
    n_box = sum(len(it['rbox']) for it in ds['items'])
    keys = set(it['key'] for it in ds['items'])
    if gt:
        miss = len(set(gt) - keys)
        extra = len(keys - set(gt))
        if miss or extra:
            issues.append('G1 id/文件名不完全对齐：GT 有而预测缺 %d，预测多出 %d' % (miss, extra))
    scores = np.concatenate([it['scores'] for it in ds['items'] if len(it['scores'])]) if n_box else np.zeros(0)
    if len(scores):
        if abs(scores.min() - a.thr) > 0.02 and scores.min() < a.thr * 0.5:
            issues.append('G2 最小分数 %.5f 远低于声明阈值 %.3f（全量落盘？框数会被放大）'
                          % (scores.min(), a.thr))
    wr = 0
    tot = 0
    for it in ds['items']:
        if len(it['rbox']):
            wr += int((it['rbox'][:, 2] < it['rbox'][:, 3]).sum())
            tot += len(it['rbox'])
    if tot and wr / tot > 0.05:
        issues.append('G3 %.1f%% 的框 w<h（宿主是 ultralytics/DETR 类约定，已自动 canonical 化）'
                      % (100 * wr / tot))
    out = dict(fmt=ds['fmt'], n_records=len(ds['items']), n_boxes=n_box,
               score_min=round(float(scores.min()), 5) if len(scores) else None,
               score_p50=round(float(np.median(scores)), 5) if len(scores) else None,
               frac_w_lt_h=round(wr / tot, 4) if tot else None,
               issues=issues, notes=ds.get('notes', [])[:5])
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def cmd_normalize(a):
    from obbdata import reader, writer
    ds = reader.load(a.pred)
    os.makedirs(a.out, exist_ok=True)
    gt_name2id = {}
    if a.gt:
        gt, _ = _load_gt(a.gt)
        gt_name2id = {fn: it['key'] for fn, it in gt.items()}
    recs, items, missing_id = [], [], 0
    for it in ds['items']:
        key = it['key']
        recs.append((key, it['rbox'], it['scores'], (it['W'], it['H']), None))
        if gt_name2id and key in gt_name2id:
            items.append((gt_name2id[key], it['rbox'], it['scores'],
                          np.zeros(len(it['rbox']), np.int64), (it['W'], it['H'])))
        else:
            missing_id += 1
    n1, m1 = writer.write_ours_jsonl(os.path.join(a.out, 'predictions.jsonl'), recs,
                                     score_thr=a.thr, gt_path=a.gt, clip_wh=a.clip)
    n2 = 0
    if items:
        n2, _ = writer.write_coco_results(os.path.join(a.out, 'results_coco.json'), items,
                                          score_thr=a.thr, gt_path=a.gt, cat_map={0: a.cat})
    print(json.dumps(dict(written_ours=n1, written_coco=n2, n_records=len(ds['items']),
                          images_without_gt_id=missing_id, out=a.out,
                          meta=os.path.join(a.out, 'predictions.jsonl.meta.json')),
                     ensure_ascii=False, indent=1))


def cmd_apply(a):
    from PIL import Image
    from obbdata import reader, writer
    from hook.adapters import enr_from_ultralytics, enr_from_detr
    from hook.v9_insert import V9Inserter, SafetyPolicy
    from hook.v9_knobs import stage1, stage2
    from obbdata.canonical import to_canonical

    ds = reader.load(a.pred)
    by = {it['key']: it for it in ds['items']}
    ins = V9Inserter(a.seed, device=a.device, fast=bool(a.fast),
                     policy=SafetyPolicy(mode=a.policy)) if a.arm != 'identity' else None
    out_recs = []
    n_in = n_out = 0
    for key, it in by.items():
        stage = to_canonical(it['rbox'], 'le90')
        sc = it['scores']
        lb = np.zeros(len(sc), np.int64)
        if a.arm == 'identity':
            bd = None
            new, nsc = stage, sc
        else:
            bd = enr_from_ultralytics(np.concatenate([stage, sc[:, None], lb[:, None]], 1),
                                      frame=(it['W'], it['H']), group_iou=a.group_iou,
                                      score_thr=a.pool_thr, max_num=a.max_num) \
                if a.host == 'yolo' else \
                enr_from_detr(stage, sc, lb, frame=(it['W'], it['H']), group_iou=a.group_iou,
                              score_thr=a.pool_thr, max_num=a.max_num)
            sb, nsc, _ = bd.survivors()
            if a.arm == 'vote':
                if not len(sb):
                    new = sb
                else:
                    st = stage1(ins, bd, np.asarray(Image.open(_img_path(a.images, key)).convert('RGB')))
                    new = stage2(st, lam=0.0)
            else:
                lam = float(a.arm[3:]) if a.arm.startswith('lam') else 0.25
                if not len(sb):
                    new = sb
                else:
                    st = stage1(ins, bd, np.asarray(Image.open(_img_path(a.images, key)).convert('RGB')))
                    new = stage2(st, lam=lam, anchor=sb)
        n_in += len(stage)
        n_out += len(new)
        out_recs.append((key, new, nsc, (it['W'], it['H']), None))
    os.makedirs(a.out, exist_ok=True)
    n, meta = writer.write_ours_jsonl(os.path.join(a.out, 'predictions.jsonl'), out_recs,
                                      score_thr=a.thr, gt_path=a.gt)
    print(json.dumps(dict(arm=a.arm, host=a.host, boxes_in=n_in, boxes_out=n_out,
                          written=n, out=a.out), ensure_ascii=False, indent=1))


def cmd_calibrate(a):
    from hook import calibrate as C
    sys.argv = ['calibrate', '--dir', a.dir, '--baseline', a.baseline, '--iou', str(a.iou),
                '--n-boot', str(a.n_boot), '--gt', a.gt]
    if a.out:
        sys.argv += ['--out', a.out]
    C.main()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('audit'); p.add_argument('--pred', required=True)
    p.add_argument('--gt', default=None); p.add_argument('--thr', type=float, default=0.3)
    p.set_defaults(fn=cmd_audit)

    p = sub.add_parser('normalize'); p.add_argument('--pred', required=True)
    p.add_argument('--gt', default=None); p.add_argument('--thr', type=float, default=0.3)
    p.add_argument('--cat', type=int, default=1, help='写 COCO results 时的 category_id（v3 coco GT 是 1）')
    p.add_argument('--clip', type=float, nargs=2, default=None)
    p.add_argument('--out', required=True); p.set_defaults(fn=cmd_normalize)

    p = sub.add_parser('apply'); p.add_argument('--pred', required=True)
    p.add_argument('--images', required=True, help='tile 图目录（与框同一坐标系、未归一化）')
    p.add_argument('--gt', default=None); p.add_argument('--thr', type=float, default=0.3)
    p.add_argument('--pool-thr', type=float, default=0.01)
    p.add_argument('--group-iou', type=float, default=0.1)
    p.add_argument('--max-num', type=int, default=100)
    p.add_argument('--host', choices=['yolo', 'detr'], default='yolo')
    p.add_argument('--arm', default='vote', help='identity | vote | lam0.25 | lam1.0')
    p.add_argument('--policy', default='strict'); p.add_argument('--seed', type=int, default=101)
    p.add_argument('--device', default='cpu'); p.add_argument('--fast', type=int, default=0)
    p.add_argument('--out', required=True); p.set_defaults(fn=cmd_apply)

    p = sub.add_parser('calibrate'); p.add_argument('--dir', required=True)
    p.add_argument('--baseline', default='arm_identity.npz')
    p.add_argument('--iou', type=float, default=0.75); p.add_argument('--n-boot', type=int, default=1000)
    p.add_argument('--gt', default='/data1/wzh26/data/gzda_v3_human_del/'
                                   'annotations/instances_test_rbox.json')
    p.add_argument('--out', default=None); p.set_defaults(fn=cmd_calibrate, fn_raw=True)

    a = ap.parse_args()
    if a.cmd == 'audit':
        return cmd_audit(a)
    return a.fn(a)


if __name__ == '__main__':
    main()
