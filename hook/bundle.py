"""NMS 之后的统一「原生 NMS 记录」：PostNMSBundle + 外部 NMS 重建（ENR）。

为什么需要它：V9 精修模块的投票阶段要三样宿主内部信息
  (a) NMS 之前的候选框全集（含被抑制的），(b) 最终 keep 索引（未按 max_per_img 截断），
  (c) 那次 NMS 的 iou 阈值。
不同框架这三样东西出现在不同位置（mmrotate 在 multiclass_nms_rotated 内部、YOLO26 的
end2end 头根本没有 NMS、DETR 只有 topk），所以**不能**把模块直接挂在"某框架的 NMS 函数后"。

本模块给出一个与框架无关的做法：外部 NMS 重建（External NMS Reconstruction, ENR）
  1) 从宿主拿"候选池"（低分阈值的输出即可，任何框架都能给）；
  2) 用**同一个** iou 阈值、同类硬 NMS 在外部重跑一次，得到 keep；
  3) 断言重跑结果与宿主最终输出一致（对齐检查），否则拒绝插入并报错。
这样模块与宿主零内部耦合，且分组语义可复现、可审计。
"""
from __future__ import annotations

import numpy as np

from obbdata.canonical import obb_iou_matrix, to_canonical


class PostNMSBundle(object):
    """一次原生最终 NMS 的完整记录（box 一律 canonical le90 弧度）。"""

    def __init__(self, boxes, scores, labels, keep, nms_iou, frame, source=''):
        self.boxes = np.asarray(boxes, np.float64).reshape(-1, 5)
        self.scores = np.asarray(scores, np.float64).reshape(-1)
        self.labels = np.asarray(labels, np.int64).reshape(-1)
        self.keep = np.asarray(keep, np.int64).reshape(-1)
        self.nms_iou = float(nms_iou)
        self.frame = tuple(frame) if frame is not None else None   # (W,H) 坐标系尺寸
        self.source = source

    def __len__(self):
        return len(self.keep)

    def survivors(self):
        return self.boxes[self.keep], self.scores[self.keep], self.labels[self.keep]

    def check(self):
        """返回问题列表（空 = 通过）。任何一条都属于"会静默出错"的类别。"""
        p = []
        if len(self.boxes) and not np.isfinite(self.boxes).all():
            p.append('boxes 含 NaN/Inf')
        if len(self.boxes) and (self.boxes[:, 2:4] <= 0).any():
            p.append('存在 w<=0 或 h<=0 的候选框')
        if len(self.scores) != len(self.boxes):
            p.append('scores 与 boxes 数量不一致 %d vs %d' % (len(self.scores), len(self.boxes)))
        if len(self.labels) != len(self.boxes):
            p.append('labels 与 boxes 数量不一致')
        if len(self.keep) and (self.keep >= len(self.boxes)).any():
            p.append('keep 索引越界')
        if self.frame is not None and len(self.boxes):
            W, H = self.frame
            out = ((self.boxes[:, 0] < -0.05 * W) | (self.boxes[:, 0] > 1.05 * W) |
                   (self.boxes[:, 1] < -0.05 * H) | (self.boxes[:, 1] > 1.05 * H))
            if out.mean() > 0.005:
                p.append('%.2f%% 的框中心落在坐标系外 -> 疑似坐标系不匹配' % (100 * out.mean()))
        if len(self.keep) > 1:
            sc = self.scores[self.keep]
            if (np.diff(sc) > 1e-9).any():
                p.append('survivors 未按分数降序（模块输出顺序 = survivor 顺序，下游会被打乱）')
        return p


def hard_nms_rotated(boxes, scores, labels, iou_thr=0.1, max_num=-1):
    """同类硬 NMS（按分数降序贪心），返回 keep 索引。与 mmrotate multiclass_nms_rotated 等价语义。"""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 5)
    scores = np.asarray(scores, np.float64).reshape(-1)
    labels = np.asarray(labels, np.int64).reshape(-1)
    keep = []
    for lab in np.unique(labels):
        idx = np.where(labels == lab)[0]
        idx = idx[np.argsort(-scores[idx], kind='stable')]
        if len(idx) == 0:
            continue
        try:
            from obbdata.canonical import obb_iou_matrix_pre as _pre
            iou = _pre(boxes[idx], boxes[idx], 0.02)
        except Exception:
            iou = obb_iou_matrix(boxes[idx], boxes[idx])
        alive = np.ones(len(idx), bool)
        for a in range(len(idx)):
            if not alive[a]:
                continue
            keep.append(idx[a])
            alive[(iou[a] > iou_thr)] = False
            alive[a] = False
    keep = np.asarray(sorted(keep, key=lambda i: -scores[i]), np.int64)
    if max_num is not None and max_num > 0:
        keep = keep[:max_num]
    return keep


def bundle_from_pool(pool_boxes, pool_scores, pool_labels, nms_iou=0.1, frame=None,
                     max_num=-1, source='pool'):
    """ENR：候选池 -> 重跑同类硬 NMS -> Bundle。"""
    b = to_canonical(pool_boxes, 'le90')
    s = np.asarray(pool_scores, np.float64)
    l = np.asarray(pool_labels, np.int64)
    keep = hard_nms_rotated(b, s, l, nms_iou, max_num)
    return PostNMSBundle(b, s, l, keep, nms_iou, frame, source)


def bundle_identity(boxes, scores, labels, nms_iou=0.1, frame=None, source='identity'):
    """宿主已做完 NMS / 没有候选池时的退化 Bundle（投票阶段退化为 b=自身）。"""
    b = to_canonical(boxes, 'le90')
    s = np.asarray(scores, np.float64)
    l = np.asarray(labels, np.int64)
    keep = np.argsort(-s, kind='stable').astype(np.int64)
    return PostNMSBundle(b, s, l, keep, nms_iou, frame, source)


def assert_consistent(bundle, final_boxes, final_scores, final_labels, atol=1e-3):
    """把 Bundle 的 survivors 与宿主自己的最终输出逐项对齐（坐标系/顺序/数值都校验）。"""
    sb, ss, sl = bundle.survivors()
    fb = to_canonical(np.asarray(final_boxes, np.float64).reshape(-1, 5), 'le90')
    fs = np.asarray(final_scores, np.float64).reshape(-1)
    fl = np.asarray(final_labels, np.int64).reshape(-1)
    if len(sb) != len(fb):
        raise AssertionError('survivor 数量不一致：bundle %d vs host %d（keep 阈值/类别处理可能不同）'
                             % (len(sb), len(fb)))
    if len(sb) == 0:
        return True
    d = np.abs(sb - fb).max()
    if d > atol:
        raise AssertionError('survivor 坐标最大偏差 %.4g > %.4g（坐标系或角度约定不一致）' % (d, atol))
    if np.abs(ss - fs).max() > 1e-6:
        raise AssertionError('survivor 分数不一致')
    if not np.array_equal(sl, fl):
        raise AssertionError('survivor 类别不一致')
    return True
