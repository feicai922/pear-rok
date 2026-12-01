"""各框架的「原生最终 NMS 记录」适配器（只读捕获 + ENR 重建），不改宿主内部。

提供：
  capture_mmrotate0x(head_module)   包装 multiclass_nms_rotated（mmrotate 0.x，本仓 Strip-R-CNN 用的就是这套）
  enr_from_ultralytics(dets7)       ultralytics OBB predict 的 (N,7)=[cx,cy,w,h,θ,conf,cls] -> Bundle
  enr_from_detr(boxes5, scores, labels)  DETR/RiO topk 输出 -> Bundle
  bundle_from_final(...)            宿主已 NMS 完、拿不到候选池时的退化 Bundle

关键事实（调研结论）：
  * mmrotate 0.x 的 multiclass_nms_rotated 是「按 label 平移坐标后做一次类无关 nms_rotated」，
    等价于「同类硬 NMS」（`tests` 里有等价性自测）；
  * ultralytics 8.4.40 的 yolo26-obb 是 end2end（nms.py:66-70 旁路），**没有 NMS**；
  * RiO-DETR 只有 topk(300)，也没有 NMS。
  后两者只能靠 ENR：把最终输出当候选池，用分组阈值重新跑一次同类硬 NMS 得到 keep。
"""
from __future__ import annotations

import contextlib
from unittest.mock import patch

import numpy as np

from .bundle import PostNMSBundle, bundle_from_pool, bundle_identity, hard_nms_rotated


# ---------------------------------------------------------------- mmrotate 0.x
def flatten_candidates(multi_bboxes, multi_scores, score_thr, score_factors=None):
    """复刻 mmrotate/core/post_processing/bbox_nms_rotated.py:33-58 的展平+阈值逻辑。"""
    n = multi_bboxes.shape[0]
    num_classes = np.asarray(multi_scores).shape[1] - 1
    if multi_bboxes.shape[1] > 5:
        bboxes = multi_bboxes.view(n, -1, 5)[:, 0, :]
    else:
        bboxes = multi_bboxes
    scores = multi_scores[:, :-1]
    labels = np.arange(num_classes)
    bboxes = np.broadcast_to(bboxes[:, None, :], (n, num_classes, 5)).reshape(-1, 5)
    scores = scores.reshape(-1)
    labels = np.broadcast_to(labels[None, :], (n, num_classes)).reshape(-1)
    if score_factors is not None:
        # mmrotate 在算 valid_mask 之后才乘 factors（:49 vs :55），这里保持同序
        pass
    valid = scores > score_thr
    return bboxes[valid], scores[valid], labels[valid].astype(np.int64)


@contextlib.contextmanager
def capture_mmrotate0x(head_module, nms_key='iou_thr', frame=None, sink=None):
    """包装 head_module 里已经 import 进来的 multiclass_nms_rotated，捕获 (候选, keep, 阈值)。

    用法：
        with capture_mmrotate0x(head_mod) as calls:
            outs = model(return_loss=False, rescale=True, **data)
        bundle = calls[0]          # 一个 PostNMSBundle
        assert_consistent(bundle, outs[0][0], ...)   # 建议立刻对齐
    """
    fn = getattr(head_module, 'multiclass_nms_rotated')
    calls = sink if sink is not None else []

    def wrapper(multi_bboxes, multi_scores, score_thr, nms, max_num=-1, score_factors=None,
                return_inds=False):
        iou = nms[nms_key] if isinstance(nms, dict) else nms.iou_thr
        b, s, l = flatten_candidates(_np(multi_bboxes), _np(multi_scores), score_thr, score_factors)
        keep = hard_nms_rotated(b, s, l, iou, max_num)
        calls.append(PostNMSBundle(b, s, l, keep, iou, frame=frame, source='mmrotate0x'))
        return fn(multi_bboxes, multi_scores, score_thr, nms, max_num, score_factors, return_inds)

    with patch.object(head_module, 'multiclass_nms_rotated', wrapper):
        yield calls


def _np(t):
    try:
        import torch
        if isinstance(t, torch.Tensor):
            return t.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(t)


# ---------------------------------------------------------------- ultralytics
def enr_from_ultralytics(dets7, frame, group_iou=0.1, score_thr=0.0, max_num=-1):
    """(N,7)=[cx,cy,w,h,θ,conf,cls]（原图尺度、θ 弧度、可能 w<h）-> Bundle。

    走 ENR：conf 过滤后的全量预测当候选池，用 group_iou 重跑同类硬 NMS 得到 keep。
    """
    d = np.asarray(dets7, np.float64).reshape(-1, 7)
    if score_thr > 0:
        d = d[d[:, 5] >= score_thr]
    if len(d) == 0:
        return PostNMSBundle(np.zeros((0, 5)), np.zeros(0), np.zeros(0, np.int64),
                             np.zeros(0, np.int64), group_iou, frame, 'ultralytics-enr')
    # ultralytics: θ∈(-π/4,3π/4)，w,h 不排序 -> canonical 会处理
    return bundle_from_pool(d[:, :5], d[:, 5], d[:, 6].astype(np.int64), group_iou,
                            frame=frame, max_num=max_num, source='ultralytics-enr')


# ---------------------------------------------------------------- DETR 系
def enr_from_detr(boxes5, scores, labels, frame, group_iou=0.1, score_thr=0.0, max_num=-1):
    """RiO-DETR 的 topk 输出 -> Bundle（同样走 ENR；无 NMS 的宿主只能这么建分组）。"""
    b = np.asarray(boxes5, np.float64).reshape(-1, 5)
    s = np.asarray(scores, np.float64).reshape(-1)
    l = np.asarray(labels, np.int64).reshape(-1)
    if score_thr > 0:
        m = s >= score_thr
        b, s, l = b[m], s[m], l[m]
    return bundle_from_pool(b, s, l, group_iou, frame=frame, max_num=max_num, source='detr-enr')


def bundle_from_final(boxes5, scores, labels, frame, nms_iou=0.1):
    """宿主已 NMS 完且拿不到候选池：退化 Bundle（投票阶段退化为 b=自身）。"""
    return bundle_identity(boxes5, scores, labels, nms_iou, frame=frame, source='final-only')
