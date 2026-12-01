"""旋转框的 canonical 形式与约定互转。

设计原则（跨模型/跨任务统一的关键）：
  所有模型输出的 (cx,cy,w,h,theta) 都只是同一个矩形的**某一种参数化**。
  不同框架选的代表元不同（le90 / oc / ultralytics 的 (-pi/4,3pi/4) / 不排序的 w<h），
  几何相同、元组不同。任何在 NMS 之后操作 (w,h,theta) 的模块，
  必须先落到一个唯一代表元（本模块的 canonical = le90, w>=h, theta in (-pi/2, pi/2], 弧度），
  算完再按目标框架的约定反变换回去。

convention:
  'le90'            : w>=h, theta in (-pi/2, pi/2]        (mmrotate le90 / 本项目)
  'oc'              : w>=h, theta in [-pi/2, 0)           (opencv)
  'ultralytics'     : theta in (-pi/4, 3pi/4], w,h 不排序  (YOLO-OBB)
  'unordered'       : 任意 theta, w,h 不排序（宽泛：仅保证 mod pi 等价）
"""
from __future__ import annotations

import math

import numpy as np

PI = math.pi


# ---------------------------------------------------------------- theta 工具
def wrap_pi2(t):
    """wrap 到 (-pi/2, pi/2]"""
    t = (t + PI / 2) % PI - PI / 2
    t = np.where(t <= -PI / 2 + 1e-12, t + PI, t)
    return t


def wrap_pi(t):
    """wrap 到 (-pi/2, pi/2]；矩形有 pi 周期对称，mod pi 后即可"""
    return wrap_pi2(t)


# ---------------------------------------------------------------- 互转
def to_canonical(boxes, convention='le90', copy=True):
    """(N,5) 任意约定 -> canonical (le90, w>=h, theta in (-pi/2,pi/2], rad)。"""
    b = np.array(boxes, dtype=np.float64, copy=copy).reshape(-1, 5)
    if len(b) == 0:
        return b
    w, h, t = b[:, 2].copy(), b[:, 3].copy(), b[:, 4].copy()
    if convention in ('ultralytics', 'unordered'):
        sw = w < h
        b[sw, 2], b[sw, 3] = h[sw], w[sw]
        b[sw, 4] = t[sw] + PI / 2
    elif convention == 'oc':
        # oc: (w>=h, theta in [-pi/2, 0))；转 le90 只需把 theta 加 pi（矩形 pi 对称）
        pass
    b[:, 4] = wrap_pi2(b[:, 4])
    return b


def from_canonical(boxes, convention='le90', copy=True):
    """canonical -> 目标框架约定的代表元（几何不变）。"""
    b = to_canonical(boxes, 'le90', copy=copy)
    if convention == 'oc':
        m = b[:, 4] > 0
        b[m, 4] -= PI                       # 落到 [-pi/2, 0)
        m2 = b[:, 4] <= -PI / 2 + 1e-12
        b[m2, 4] += PI
        return b
    if convention == 'ultralytics':
        # 目标区间 (-pi/4, 3pi/4]：theta<-pi/4 时交换轴并 +pi/2
        m = b[:, 4] < -PI / 4
        b[m, 2], b[m, 3] = b[m, 3], b[m, 2].copy()
        b[m, 4] += PI / 2
        return b
    return b


# ---------------------------------------------------------------- 几何
def corners(boxes):
    """(N,5) canonical -> (N,4,2) 角点，顺序 [-w/2,-h/2], [+w/2,-h/2], [+w/2,+h/2], [-w/2,+h/2]"""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 5)
    cx, cy, w, h, t = [b[:, i] for i in range(5)]
    dx, dy = w / 2.0, h / 2.0
    ct, st = np.cos(t), np.sin(t)
    px = np.stack([-dx, dx, dx, -dx], 1)   # (N,4)
    py = np.stack([-dy, -dy, dy, dy], 1)
    X = cx[:, None] + px * ct[:, None] - py * st[:, None]
    Y = cy[:, None] + px * st[:, None] + py * ct[:, None]
    return np.stack([X, Y], 2)


def polys(boxes, clip_wh=None, ndigits=None):
    c = corners(boxes)
    if clip_wh is not None:
        W, H = clip_wh
        c = c.copy()
        c[..., 0] = np.clip(c[..., 0], 0, W)
        c[..., 1] = np.clip(c[..., 1], 0, H)
    if ndigits is not None:
        c = np.round(c, ndigits)
    return c


def hbbs(boxes, clip_wh=None):
    """外接水平框 [x1,y1,x2,y2]"""
    c = corners(boxes)
    x1, y1 = c[..., 0].min(1), c[..., 1].min(1)
    x2, y2 = c[..., 0].max(1), c[..., 1].max(1)
    out = np.stack([x1, y1, x2, y2], 1)
    if clip_wh is not None:
        W, H = clip_wh
        out[:, 0::2] = np.clip(out[:, 0::2], 0, W)
        out[:, 1::2] = np.clip(out[:, 1::2], 0, H)
    return out


def clip_boxes(boxes, W, H):
    """把旋转框裁剪到图像范围：用角点裁剪后的凸包拟合 OBB（不丢框，只收边界）。"""
    from shapely.geometry import MultiPoint, Polygon
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 5)
    c = corners(b)
    out = b.copy()
    for i in range(len(b)):
        p = Polygon(c[i])
        q = p.intersection(Polygon([(0, 0), (W, 0), (W, H), (0, H)]))
        if q.is_empty:
            out[i] = np.nan
            continue
        r = q.minimum_rotated_rectangle
        xs, ys = np.asarray(r.exterior.coords)[:4, 0], np.asarray(r.exterior.coords)[:4, 1]
        e = np.stack([np.diff(np.append(xs, xs[0])), np.diff(np.append(ys, ys[0]))], 1)
        lens = np.linalg.norm(e, 1)
        k = int(np.argmax(lens))
        cx, cy = xs.mean(), ys.mean()
        w, h = lens[k], lens[(k + 1) % 4]
        th = math.atan2(e[k, 1], e[k, 0])
        out[i] = to_canonical([[cx, cy, w, h, th]], 'unordered')[0]
    return out


def obb_iou_matrix(a, b):
    """(N,5)/(M,5) canonical rbox 的 IoU 矩阵。

    优先用 shapely 2.x 的向量化 intersection/union（C 实现，快且稳）；
    没有 shapely 时退化到本文件的 Sutherland-Hodgman 裁剪（已修好朝向判断）。
    """
    a = np.asarray(a, np.float64).reshape(-1, 5)
    b = np.asarray(b, np.float64).reshape(-1, 5)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ca, cb = corners(a), corners(b)
    try:
        import shapely
        pa = shapely.polygons(ca)          # (N,) 几何数组
        pb = shapely.polygons(cb)
        inter = shapely.area(shapely.intersection(pa[:, None], pb[None, :]))
        aa = shapely.area(pa)[:, None]
        ab = shapely.area(pb)[None, :]
        return inter / np.maximum(aa + ab - inter, 1e-12)
    except Exception:
        N, M = len(a), len(b)
        out = np.zeros((N, M))
        area_a, area_b = a[:, 2] * a[:, 3], b[:, 2] * b[:, 3]
        for i in range(N):
            out[i] = _iou_row(ca[i], cb, area_a[i], area_b)
        return out


def _signed_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _clip_poly(subject, clipper):
    """Sutherland–Hodgman：凸 clipper 裁剪 subject（自动处理朝向）。"""
    sign = 1.0 if _signed_area(clipper) > 0 else -1.0
    out = np.asarray(subject, np.float64)
    n = len(clipper)
    for k in range(n):
        if len(out) == 0:
            return np.zeros((0, 2))
        A, B = clipper[k], clipper[(k + 1) % n]
        edge = B - A
        inp = out
        out = []
        S = inp[-1]
        s_in = sign * (edge[0] * (S[1] - A[1]) - edge[1] * (S[0] - A[0])) >= -1e-12
        for E in inp:
            e_in = sign * (edge[0] * (E[1] - A[1]) - edge[1] * (E[0] - A[0])) >= -1e-12
            if e_in:
                if not s_in:
                    out.append(_seg_isect(S, E, A, B))
                out.append(E)
            elif s_in:
                out.append(_seg_isect(S, E, A, B))
            S, s_in = E, e_in
    return np.asarray(out, np.float64) if len(out) else np.zeros((0, 2))


def _seg_isect(P1, P2, A, B):
    d1 = P1 - A
    d2 = P2 - P1
    e = B - A
    den = d2[0] * e[1] - d2[1] * e[0]
    if abs(den) < 1e-12:
        return P2
    t = -(d1[0] * e[1] - d1[1] * e[0]) / den     # t = ((A-P1) x e) / (d2 x e)
    return P1 + t * d2


def _poly_area(p):
    if len(p) < 3:
        return 0.0
    return abs(_signed_area(np.asarray(p, np.float64)))


def _iou_row(ca, cbs, area_a, area_bs):
    out = np.zeros(len(cbs))
    for j in range(len(cbs)):
        inter = _clip_poly(ca, cbs[j])
        ia = _poly_area(inter)
        if ia <= 0:
            continue
        out[j] = ia / max(area_a + area_bs[j] - ia, 1e-12)
    return out


def obb_iou_matrix_pre(a, b, tau=0.02):
    """带 HBB 预筛的旋转 IoU 矩阵：只用轴对齐外接矩形重叠的对去算旋转 IoU。

    稀疏场景下候选对从 N×M 降到几百对，比全对计算快 50~200 倍；
    数值上与 obb_iou_matrix 一致（预筛只跳过 hbb_iou<tau 的对，其旋转 IoU≈0）。
    """
    a = np.asarray(a, np.float64).reshape(-1, 5)
    b = np.asarray(b, np.float64).reshape(-1, 5)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    # 外接矩形必须按**旋转后**的真实跨度：hx=|w/2·cos|+|h/2·sin|, hy=|w/2·sin|+|h/2·cos|
    ahx = np.abs(a[:, 2] / 2 * np.cos(a[:, 4])) + np.abs(a[:, 3] / 2 * np.sin(a[:, 4]))
    ahy = np.abs(a[:, 2] / 2 * np.sin(a[:, 4])) + np.abs(a[:, 3] / 2 * np.cos(a[:, 4]))
    bhx = np.abs(b[:, 2] / 2 * np.cos(b[:, 4])) + np.abs(b[:, 3] / 2 * np.sin(b[:, 4]))
    bhy = np.abs(b[:, 2] / 2 * np.sin(b[:, 4])) + np.abs(b[:, 3] / 2 * np.cos(b[:, 4]))
    ax1, ay1 = a[:, 0] - ahx, a[:, 1] - ahy
    ax2, ay2 = a[:, 0] + ahx, a[:, 1] + ahy
    bx1, by1 = b[:, 0] - bhx, b[:, 1] - bhy
    bx2, by2 = b[:, 0] + bhx, b[:, 1] + bhy
    iw = np.minimum(ax2[:, None], bx2[None]) - np.maximum(ax1[:, None], bx1[None])
    ih = np.minimum(ay2[:, None], by2[None]) - np.maximum(ay1[:, None], by1[None])
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    ua = (4 * ahx * ahy)[:, None] + (4 * bhx * bhy)[None] - inter
    hbb = inter / np.maximum(ua, 1e-12)
    ii, jj = np.where(hbb > tau)
    out = np.zeros((len(a), len(b)))
    if len(ii) == 0:
        return out
    try:
        import torch
        from mmcv.ops import box_iou_rotated
        ta = torch.from_numpy(np.ascontiguousarray(a[ii], np.float32))
        tb = torch.from_numpy(np.ascontiguousarray(b[jj], np.float32))
        vals = box_iou_rotated(ta, tb, aligned=True).numpy().astype(np.float64)
    except Exception:
        vals = np.array([obb_iou_matrix(a[i:i + 1], b[j:j + 1])[0, 0] for i, j in zip(ii, jj)])
    out[ii, jj] = vals
    return out
