"""V9 插入的三类风险消融：
  R1 坐标系错配：把 rgb 缩到 512 但框仍是 1024 尺度（绕过 frame_guard）-> 量化"静默坏掉"有多坏
  R2 角度约定：不规范化（允许 w<h / 非 le90）直接喂 -> 投票的轴交换逻辑是否仍然工作
  R3 无候选池（identity bundle，b=自身）-> 投票贡献有多大，丢了多少收益
用法: python tools/risk_ablation.py --n 100 --device cpu
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

sys.path.insert(0, '/data1/wzh26/code_obb')
from obbdata import reader                                  # noqa: E402
from obbdata.canonical import obb_iou_matrix, to_canonical   # noqa: E402
from hook.bundle import bundle_from_pool, bundle_identity    # noqa: E402
from hook.v9_insert import V9Inserter, SafetyPolicy, _rgb_to_tensor   # noqa: E402
from hook.v9_knobs import stage1, stage2                     # noqa: E402

B = '/data1/wzh26/vectorllm_v3_obb/output'
OURS = f'{B}/std_gzda3test/ours_12e_ep12/predictions.jsonl'
YOLO = f'{B}/std_gzda3test/yolo26n_obb_ep60/predictions.jsonl'
GT = '/data1/wzh26/data/gzda_v3_human_del/annotations/instances_test_rbox.json'
IMGD = '/data1/wzh26/data/gzda_v3_human_del_jpg/images/test/%s.jpg'


def best_iou(boxes, gt):
    if len(boxes) == 0 or len(gt) == 0:
        return np.zeros(len(boxes))
    return obb_iou_matrix(boxes, gt).max(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--thr', type=float, default=0.3)
    ap.add_argument('--nms-iou', type=float, default=0.1)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--out', default='/data1/wzh26/code_obb/work_dirs/probe_v9')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    gt_all, _ = reader.load_gt_as_file_name(GT)
    ours = {it['key']: it for it in reader.load(OURS)['items']}
    yolo = {it['key']: it for it in reader.load(YOLO)['items']}
    names = sorted(set(gt_all) & set(ours) & set(yolo))[:a.n]

    ins = V9Inserter(encoder_seed=a.seed, device=a.device, fast=False, policy=SafetyPolicy(mode='off'))
    arms = {k: [] for k in ('baseline_vote', 'ok_lam1', 'ok_lam0.25', 'bad_frame_lam1',
                            'bad_frame_lam0.25', 'no_canon_lam1', 'identity_lam1', 'identity_lam0.25',
                            'bad_letterbox_lam1', 'bad_imagenet_norm_lam1')}
    t0 = time.time()
    for t, k in enumerate(names):
        rgb = np.asarray(Image.open(IMGD % os.path.splitext(k)[0]).convert('RGB'))
        H, W = rgb.shape[:2]
        o, y = ours[k], yolo[k]
        pb = np.concatenate([o['rbox'], y['rbox']], 0)
        ps = np.concatenate([o['scores'], y['scores']], 0)
        m = ps >= a.thr
        pb, ps = pb[m], ps[m]
        if not len(pb):
            continue
        g = gt_all[k]['rbox']
        bundle = bundle_from_pool(pb, ps, np.zeros(len(ps), np.int64), a.nms_iou, frame=(W, H))
        ref_b, ref_s, _ = bundle.survivors()
        st = stage1(ins, bundle, rgb)
        vb = st['b'].numpy().astype(np.float64)
        arms['baseline_vote'] += list(best_iou(vb, g))
        arms['ok_lam1'] += list(best_iou(stage2(st, lam=1.0), g))
        arms['ok_lam0.25'] += list(best_iou(stage2(st, lam=0.25), g))
        # R1: rgb 缩到 512，框不动（模拟"传错分辨率的图"）
        t_rgb = _rgb_to_tensor(rgb)[None]
        small = F.interpolate(t_rgb, size=(H // 2, W // 2), mode='bilinear', align_corners=False)[0]
        bundle_bad = bundle_from_pool(pb, ps, np.zeros(len(ps), np.int64), a.nms_iou, frame=(W, H))
        ins_bad = ins
        st_bad = stage1_bad(ins_bad, bundle_bad, small)
        arms['bad_frame_lam1'] += list(best_iou(stage2(st_bad, lam=1.0), g))
        arms['bad_frame_lam0.25'] += list(best_iou(stage2(st_bad, lam=0.25), g))
        # R1b: letterbox 错配（内容缩到 0.75 再补边到 1024，框仍是 1024 尺度）
        lb = torch.zeros_like(t_rgb[0])
        inner = F.interpolate(t_rgb, size=(int(H * 0.75), int(W * 0.75)), mode='bilinear', align_corners=False)[0]
        lb[:, :inner.shape[-2], :inner.shape[-1]] = inner
        st_lb = stage1_bad(ins_bad, bundle_from_pool(pb, ps, np.zeros(len(ps), np.int64), a.nms_iou, frame=(W, H)), lb)
        arms['bad_letterbox_lam1'] += list(best_iou(stage2(st_lb, lam=1.0), g))
        # R1c: 误传归一化后的张量（ImageNet mean/std）
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        nrm = (t_rgb[0] - mean) / std
        st_nm = stage1_bad(ins_bad, bundle_from_pool(pb, ps, np.zeros(len(ps), np.int64), a.nms_iou, frame=(W, H)), nrm)
        arms['bad_imagenet_norm_lam1'] += list(best_iou(stage2(st_nm, lam=1.0), g))
        # R2: 不规范化（unordered）
        b2 = bundle_from_pool(pb, ps, np.zeros(len(ps), np.int64), a.nms_iou, frame=(W, H))
        b2.boxes = np.asarray(pb, np.float64).reshape(-1, 5)     # 原始（可能 w<h / 非 le90 排布）
        st2 = stage1(ins, b2, rgb)
        arms['no_canon_lam1'] += list(best_iou(stage2(st2, lam=1.0), g))
        # R3: identity bundle（无候选池，b=survivor 自身）
        idb = bundle_identity(ref_b, ref_s, np.zeros(len(ref_s), np.int64), a.nms_iou, frame=(W, H))
        st3 = stage1(ins, idb, rgb)
        arms['identity_lam1'] += list(best_iou(stage2(st3, lam=1.0), g))
        arms['identity_lam0.25'] += list(best_iou(stage2(st3, lam=0.25), g))
        if (t + 1) % 50 == 0:
            print('  %d/%d %.0fs' % (t + 1, len(names), time.time() - t0), flush=True)

    def rep(x):
        x = np.asarray(x, np.float64)
        base = np.asarray(arms['baseline_vote'], np.float64)
        return dict(n=int(len(x)), mean=round(float(x.mean()), 4),
                    d_vs_vote=round(float(x.mean() - base.mean()), 4),
                    improved=round(float((x > base + 1e-6).mean()), 3),
                    regressed=round(float((x < base - 1e-6).mean()), 3))

    res = {k: rep(v) for k, v in arms.items()}
    outst = os.path.join(a.out, 'risk_ablation.json')
    json.dump(res, open(outst, 'w'), ensure_ascii=False, indent=1)
    print('\n%-20s %8s %10s %8s %8s' % ('arm', 'iou_mean', 'd_vs_vote', 'impr', 'regr'))
    for k, v in res.items():
        print('%-20s %8.4f %10.4f %8.3f %8.3f' % (k, v['mean'], v['d_vs_vote'], v['improved'], v['regressed']))
    print('->', outst)


def stage1_bad(inserter, bundle, rgb_tensor):
    """同 stage1，但允许 rgb 与 bundle.frame 不一致（绕过 frame_guard，用于演示 R1）。"""
    import hook.v9_knobs as K
    dev = inserter.device
    t_rgb = rgb_tensor.float().to(dev)
    t_boxes = torch.from_numpy(bundle.boxes.astype(np.float32)).to(dev)
    t_scores = torch.from_numpy(bundle.scores.astype(np.float32)).to(dev)
    t_labels = torch.from_numpy(bundle.labels.astype(np.int64)).to(dev)
    t_keep = torch.from_numpy(bundle.keep.astype(np.int64)).to(dev)
    from eps_refiner_v9.deploy import voting_coordinates
    from eps_refiner_v9.refiner import profiles, project
    from eps_refiner_v9.policy9 import inputs9, statistics
    from eps_refiner_v9.evidence8 import features
    with torch.inference_mode():
        b = voting_coordinates(t_boxes, t_scores, t_labels, t_keep, -1, float(bundle.nms_iou))
        if len(b) == 0:
            return dict(b=b, r=b, g=torch.ones(len(b), 2), peak=torch.ones(len(b)), n=0)
        outs = [b, b, torch.ones(len(b), 2), torch.ones(len(b))]
        bb, rr, gg, pp = [], [], [], []
        for chunk in b.split(48):
            logits = inserter.refiner.image_head.logits(profiles(t_rgb, chunk), chunk)
            r = project(logits, chunk)
            x = inputs9(features(chunk, r, logits), statistics(logits), inserter.refiner.kind)
            bb.append(chunk); rr.append(r); gg.append(inserter.refiner.policy(x))
            pp.append(logits.softmax(-1)[..., :17].amax(-1).mean((1, 2)))
    return dict(b=torch.cat(bb).cpu(), r=torch.cat(rr).cpu(), g=torch.cat(gg).cpu(),
                peak=torch.cat(pp).cpu(), n=len(b))


if __name__ == '__main__':
    main()
