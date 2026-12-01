"""轻量 AP 工具（无 torch/mmcv 依赖），供各宿主探针共用。"""
import numpy as np

from obbdata.canonical import obb_iou_matrix, to_canonical


def best_iou(boxes, gt):
    if len(boxes) == 0 or len(gt) == 0:
        return np.zeros(len(boxes))
    return obb_iou_matrix(to_canonical(boxes, 'le90'), gt).max(1)


def ap_at(gt_sub, dets, thr):
    """dets[k] = (n,6) [cx,cy,w,h,θ,score]；gt_sub[k] = (m,5) canonical。"""
    n_gt = sum(len(v) for v in gt_sub.values())
    if n_gt == 0:
        return 0.0
    scs, tps = [], []
    for k, det in dets.items():
        g = gt_sub.get(k, np.zeros((0, 5)))
        if len(det) == 0:
            continue
        if len(g) == 0:
            scs.append(det[:, 5]); tps.append(np.zeros(len(det))); continue
        M = obb_iou_matrix(to_canonical(det[:, :5], 'le90'), g)
        order = np.argsort(-det[:, 5], kind='stable')
        cov = np.zeros(len(g), bool); tp = np.zeros(len(det))
        for i in order:
            if M[i].max() >= thr:
                j = int(M[i].argmax())
                if not cov[j]:
                    cov[j] = True; tp[i] = 1
        scs.append(det[:, 5]); tps.append(tp)
    sc = np.concatenate(scs); tp = np.concatenate(tps)
    o = np.argsort(-sc, kind='stable'); tp = tp[o]
    ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mr = np.concatenate([[0.], rec, [1.]]); mp = np.concatenate([[0.], prec, [0.]])
    for i in range(len(mp) - 2, -1, -1):
        mp[i] = max(mp[i], mp[i + 1])
    idx = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[idx + 1] - mr[idx]) * mp[idx + 1]))
