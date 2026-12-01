"""V9 stats 精修模块的零训练插入器（含坐标系守卫、约定规范化、安全回退策略）。

模块本体（/data1/wzh26/code_obb/module/V9_stats_release）只接受：
    refiner(rgb[3,H,W] float32 RGB [0,1] 未归一化未 pad,  boxes[N,5] cx,cy,w,h,theta_rad,
            scores[N], classes[N] int64, keep[K] 完整 NMS keep, limit, nms_threshold)
输出：与 survivors 同数量同顺序的更新后 OBB，无第二次 NMS。

零训练插入的三类风险，本文件逐一兜住：
  R1 坐标系错配（最致命、最静默）：rgb 与 boxes 必须同一像素坐标系 → frame_guard()
  R2 角度/宽高约定不一致：YOLO(-pi/4,3pi/4)+w<h、RiO-DETR [0,pi)+w<h、mmrotate le90 → 先规范到 le90
  R3 无逐框不退化保证（模块自带评审结论：AP50 可能反降）→ SafetyPolicy 逐框回退
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field

import numpy as np
import torch

MODULE_ROOT = '/data1/wzh26/code_obb/module/V9_stats_release'
if MODULE_ROOT not in sys.path:
    sys.path.insert(0, MODULE_ROOT)

from obbdata.canonical import to_canonical, wrap_pi2        # noqa: E402


@dataclass
class SafetyPolicy:
    """逐框回退策略。默认值 = 保守（宁可不改，也不要改坏）。"""
    mode: str = 'strict'                 # strict | loose | off
    area_ratio_range: tuple = (0.25, 4.0)
    max_center_shift_ratio: float = 0.6  # 相对 sqrt(w*h)
    max_abs_dtheta_deg: float = 20.0
    min_iou_with_ref: float = 0.30


@dataclass
class Audit:
    n_in: int = 0
    n_out: int = 0
    n_accept: int = 0
    n_reject: int = 0
    reasons: dict = field(default_factory=dict)
    d_center_px: list = field(default_factory=list)
    d_theta_deg: list = field(default_factory=list)
    area_ratio: list = field(default_factory=list)
    iou_with_ref: list = field(default_factory=list)

    def summary(self):
        def st(a):
            if not a:
                return None
            a = np.asarray(a, np.float64)
            return dict(p50=round(float(np.median(a)), 4), p90=round(float(np.percentile(a, 90)), 4),
                        mean=round(float(a.mean()), 4), max=round(float(a.max()), 4))
        return dict(n_in=self.n_in, n_out=self.n_out, n_accept=self.n_accept, n_reject=self.n_reject,
                    reject_reasons=self.reasons,
                    d_center_px=st(self.d_center_px), d_theta_deg=st(self.d_theta_deg),
                    area_ratio=st(self.area_ratio), iou_with_ref=st(self.iou_with_ref))


def frame_guard(rgb, frame, bundle_boxes, strict=True):
    """校验 rgb 与 boxes 是否同一坐标系。返回 (ok, msg)。"""
    if frame is None:
        return (not strict), 'frame 未提供：无法校验坐标系（strict 模式下拒绝）'
    W, H = frame
    t = _rgb_to_tensor(rgb) if not torch.is_tensor(rgb) or rgb.ndim != 3 or rgb.shape[0] != 3 else rgb
    h, w = t.shape[-2], t.shape[-1]
    if (w, h) != (int(W), int(H)):
        return False, 'rgb 尺寸 %dx%d 与 boxes 坐标系 %dx%d 不一致（模块会按框坐标裁剪 RGB，会静默读错位置）' % (
            w, h, W, H)
    if len(bundle_boxes):
        x, y = bundle_boxes[:, 0], bundle_boxes[:, 1]
        if (x.max() > W * 1.05 or y.max() > H * 1.05 or x.min() < -0.05 * W or y.min() < -0.05 * H):
            return False, '框中心超出 rgb 范围，疑似坐标系不一致'
    return True, 'ok'


def _rgb_to_tensor(rgb):
    if isinstance(rgb, torch.Tensor):
        t = rgb
        if t.ndim == 4:
            t = t[0]
        if t.dtype == torch.uint8:
            t = t.float() / 255.0
        return t.float().contiguous()
    a = np.asarray(rgb)
    if a.ndim == 3 and a.shape[0] == 3:
        t = torch.from_numpy(np.ascontiguousarray(a))
    else:
        t = torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))
    if t.dtype == torch.uint8:
        t = t.float() / 255.0
    return t.float().contiguous()


def _iou_pair(a, b):
    from obbdata.canonical import obb_iou_matrix
    return float(obb_iou_matrix(np.asarray(a).reshape(1, 5), np.asarray(b).reshape(1, 5))[0, 0])


class V9Inserter(object):
    """把 V9 精修模块挂到任意检测器的最终 NMS 记录上（零训练、可回退、可审计）。"""

    def __init__(self, encoder_seed=101, device='cpu', fast=False, policy=None, strict_frame=True,
                 checkpoint=None, gain_dim=2, init_from=None):
        self.checkpoint = checkpoint
        self.gain_dim = gain_dim
        if gain_dim == 3:
            from train.gains3 import load_refiner3
            self.refiner = load_refiner3(checkpoint=checkpoint, init_from=init_from, device=device)
        else:
            from eps_refiner_v9 import load_refiner
            self.refiner = load_refiner(encoder_seed=encoder_seed, device=device, fast=fast,
                                        checkpoint=checkpoint)
        self.device = device
        self.policy = policy or SafetyPolicy()
        self.strict_frame = strict_frame

    @torch.inference_mode()
    def refine(self, bundle, rgb, limit=-1, apply_policy=True):
        """bundle: hook.bundle.PostNMSBundle；rgb: [3,H,W] 或 HWC，必须与 bundle.frame 同尺度。

        返回 (refined_boxes[K,5] canonical le90, audit)。顺序 = bundle.keep 顺序。
        """
        aud = Audit()
        aud.n_in = len(bundle)
        ref_boxes = bundle.boxes[bundle.keep].copy()
        if len(bundle) == 0:
            return ref_boxes, aud

        t_rgb = _rgb_to_tensor(rgb).to(self.device)
        ok, msg = frame_guard(t_rgb, bundle.frame, bundle.boxes, strict=self.strict_frame)
        if not ok:
            raise ValueError('[frame_guard] ' + msg)
        t_boxes = torch.from_numpy(bundle.boxes.astype(np.float32)).to(self.device)
        t_scores = torch.from_numpy(bundle.scores.astype(np.float32)).to(self.device)
        t_labels = torch.from_numpy(bundle.labels.astype(np.int64)).to(self.device)
        t_keep = torch.from_numpy(bundle.keep.astype(np.int64)).to(self.device)
        lim = int(limit) if limit is not None else -1

        out = self.refiner(t_rgb, t_boxes, t_scores, t_labels, t_keep, lim, float(bundle.nms_iou))
        out = to_canonical(out.detach().cpu().numpy(), 'le90')
        n = min(len(out), len(ref_boxes))
        out = out[:n]
        aud.n_out = n

        # 逐框审计 + 回退
        final = out.copy()
        for i in range(n):
            ref, new = ref_boxes[i], out[i]
            iou_ref = _iou_pair(ref, new)
            dth = abs((new[4] - ref[4] + math.pi / 2) % math.pi - math.pi / 2)
            drop = math.hypot(new[0] - ref[0], new[1] - ref[1])
            ar = (new[2] * new[3]) / max(ref[2] * ref[3], 1e-9)
            scale = math.sqrt(max(ref[2] * ref[3], 1e-9))
            aud.d_center_px.append(drop)
            aud.d_theta_deg.append(math.degrees(dth))
            aud.area_ratio.append(ar)
            aud.iou_with_ref.append(iou_ref)
            bad = None
            if not np.isfinite(new).all() or new[2] <= 0 or new[3] <= 0:
                bad = 'invalid_box'
            elif not apply_policy or self.policy.mode == 'off':
                bad = None
            else:
                p = self.policy
                if p.mode == 'strict':
                    if not (p.area_ratio_range[0] <= ar <= p.area_ratio_range[1]):
                        bad = 'area_ratio'
                    elif drop > p.max_center_shift_ratio * scale:
                        bad = 'center_shift'
                    elif math.degrees(dth) > p.max_abs_dtheta_deg:
                        bad = 'dtheta'
                    elif iou_ref < p.min_iou_with_ref:
                        bad = 'iou_with_ref'
                else:  # loose：只挡明显崩坏
                    if not (0.1 <= ar <= 10.0) or drop > 2.0 * scale or math.degrees(dth) > 45:
                        bad = 'loose_bound'
            if bad:
                final[i] = ref
                aud.n_reject += 1
                aud.reasons[bad] = aud.reasons.get(bad, 0) + 1
            else:
                aud.n_accept += 1
        return final, aud


def deconvert(boxes_canonical, convention):
    """把 canonical 结果写回宿主约定（YOLO / RiO-DETR 等要求 w<h 语义时用）。"""
    from obbdata.canonical import from_canonical
    return from_canonical(boxes_canonical, convention)
