"""DOTA 预处理：大图切块 + 标注转换（DOTA labelTxt → COCO 旋转框 json / YOLO-OBB 标签）。

DOTA 标注（每个大图一个 txt）：
    imagesource:GoogleEarth
    gsd:0.146343
    imagesize:3000,3000
    x1 y1 x2 y2 x3 y3 x4 y4 <category> <difficult>
本工具做三件事（一套切块同时产出三种落盘，保证口径一致）：
    1) 切 1024 块（stride 可配，默认 824 = 200 overlap），越界框按**面积保留率 ≥0.5** 裁到块内；
    2) 写 DOTA 格式 txt（块坐标系，供 mmrotate / 后续提交用）；
    3) 写 COCO 风格的 instances_*_rbox.json（images/annotations/categories，bbox 用 5 元组
       [cx,cy,w,h,θrad]，与 workspace 里 gzda_v3_human_del 完全一致，可直接喂 obbdata/reader）；
    4) 可选写 YOLO-OBB 数据集（images/ labels/ + data.yaml，标签为归一化 8 点）。

用法：
  python tools/dota_prepare.py --src /data1/wzh26/data/DOTA/DOTA-v1.0 --out /data1/wzh26/data/DOTA_prepared \
      --splits train val --tile 1024 --stride 824 --workers 16 --yolo 1 --jpg 1
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

DOTA_CLASSES = ['plane', 'ship', 'storage-tank', 'baseball-diamond', 'tennis-court',
                'basketball-court', 'ground-track-field', 'harbor', 'bridge', 'large-vehicle',
                'small-vehicle', 'helicopter', 'roundabout', 'soccer-ball-field', 'swimming-pool',
                'container-crane']


def read_label(path):
    """DOTA txt -> [(poly Nx2, cls, difficult)]"""
    out = []
    if not osp.exists(path):
        return out
    with open(path) as f:
        for line in f:
            t = line.strip().split()
            if len(t) < 9:
                continue
            if t[0] in ('imagesource:', 'gsd:', 'imagesize:'):
                continue
            try:
                v = list(map(float, t[:8]))
            except ValueError:
                continue
            cls = t[8]
            if cls not in DOTA_CLASSES:      # 有些源的某行缺类名（只到 difficult），跳过
                continue
            diff = int(float(t[9])) if len(t) > 9 else 0
            out.append((np.asarray(v, np.float64).reshape(-1, 2), cls, diff))
    return out


def clip_poly(poly, W, H):
    """Sutherland–Hodgman 裁到 [0,W]x[0,H]，返回 (poly, 保留面积比)。"""
    def area(p):
        if len(p) < 3:
            return 0.0
        x, y = p[:, 0], p[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    a0 = area(poly)
    if a0 <= 0:
        return np.zeros((0, 2)), 0.0
    out = poly
    for axis, lim, keep_greater in ((0, 0.0, True), (0, W, False), (1, 0.0, True), (1, H, False)):
        if len(out) == 0:
            return np.zeros((0, 2)), 0.0
        new = []
        n = len(out)
        for i in range(n):
            A, B = out[i], out[(i + 1) % n]
            a_in = (A[axis] >= lim) if keep_greater else (A[axis] <= lim)
            b_in = (B[axis] >= lim) if keep_greater else (B[axis] <= lim)
            if a_in:
                new.append(A)
            if a_in != b_in:
                t = (lim - A[axis]) / (B[axis] - A[axis]) if B[axis] != A[axis] else 0.0
                new.append(A + t * (B - A))
        out = np.asarray(new, np.float64)
    return out, area(out) / a0


def poly_to_rbox(p):
    """最小外接矩形（用 shapely），返回 canonical (cx,cy,w,h,θ) 或 None。"""
    from shapely.geometry import Polygon
    try:
        r = Polygon(p).minimum_rotated_rectangle
        if r.is_empty or r.area <= 1e-6:
            return None
        xs, ys = np.asarray(r.exterior.coords)[:4, 0], np.asarray(r.exterior.coords)[:4, 1]
    except Exception:
        return None
    e = np.stack([np.roll(xs, -1) - xs, np.roll(ys, -1) - ys], 1)
    lens = np.linalg.norm(e, axis=1)
    k = int(np.argmax(lens))
    w, h = lens[k], lens[(k + 1) % 4]
    th = float(np.arctan2(e[k, 1], e[k, 0]))
    # canonical: w>=h, θ∈(-π/2,π/2]
    if w < h:
        w, h, th = h, w, th + np.pi / 2
    th = (th + np.pi / 2) % np.pi - np.pi / 2
    if th <= -np.pi / 2 + 1e-12:
        th += np.pi
    return [float(xs.mean()), float(ys.mean()), float(w), float(h), float(th)]


def _rect_corners(rbox):
    """(cx,cy,w,h,θ) → 4 个角点展开成 8 个数（DOTA labelTxt 只接受 4 点）。"""
    cx, cy, w, h, th = rbox
    c, s_ = np.cos(th), np.sin(th)
    dx, dy = w / 2.0, h / 2.0
    pts = np.array([[-dx, -dy], [dx, -dy], [dx, dy], [-dx, dy]], np.float64)
    R = np.array([[c, -s_], [s_, c]])
    pts = pts @ R.T + np.array([cx, cy])
    return pts.reshape(-1)


def do_image(args):
    name, img_path, lab_path, out_root, tile, stride, jpg, min_keep, min_side = args
    base = osp.splitext(osp.basename(name))[0]
    im = Image.open(img_path).convert('RGB')
    W, H = im.size
    imgs_dir = osp.join(out_root, 'images')
    lab_dir = osp.join(out_root, 'labelTxt')
    os.makedirs(imgs_dir, exist_ok=True)
    os.makedirs(lab_dir, exist_ok=True)
    anns = read_label(lab_path)
    recs = []
    xs = list(range(0, max(W - tile, 0) + 1, stride))
    ys = list(range(0, max(H - tile, 0) + 1, stride))
    if xs[-1] != max(W - tile, 0):
        xs.append(max(W - tile, 0))
    if ys[-1] != max(H - tile, 0):
        ys.append(max(H - tile, 0))
    for yi, y0 in enumerate(ys):
        for xi, x0 in enumerate(xs):
            tname = '%s__%d___%d' % (base, x0, y0)
            crop = im.crop((x0, y0, min(x0 + tile, W), min(y0 + tile, H)))
            if crop.size != (tile, tile):
                canvas = Image.new('RGB', (tile, tile))
                canvas.paste(crop, (0, 0))
                crop = canvas
            ext = '.jpg' if jpg else '.png'
            dst = osp.join(imgs_dir, tname + ext)
            if not osp.exists(dst):
                crop.save(dst, quality=92) if jpg else crop.save(dst)
            lines, polys = [], []
            for poly, cls, diff in anns:
                p = poly - np.array([x0, y0])
                pc, keep = clip_poly(p, tile - 1, tile - 1)
                if keep < min_keep or len(pc) < 3:
                    continue
                r = poly_to_rbox(pc)
                if r is None or min(r[2], r[3]) < min_side:
                    continue
                q = _rect_corners(r)          # DOTA 要求正好 4 点（8 个数）
                lines.append(' '.join('%.1f' % v for v in q) + ' %s %d' % (cls, diff))
                polys.append(dict(poly=[[round(float(x), 2), round(float(y), 2)] for x, y in pc],
                                  cls=cls, rbox=[round(float(v), 3) for v in r],
                                  diff=diff, keep=round(float(keep), 3)))
            if not lines:
                continue
            with open(osp.join(lab_dir, tname + '.txt'), 'w') as f:
                f.write('imagesource:prepared\ngsd:0\nimagesize:%d,%d\n' % (tile, tile))
                f.write('\n'.join(lines) + '\n')
            recs.append(dict(tile=tname + ext, w=tile, h=tile, anns=polys))
    return dict(name=base, W=W, H=H, n_tile=len(recs), recs=recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='DOTA 根目录（含 train/val）')
    ap.add_argument('--out', required=True)
    ap.add_argument('--splits', default='train val')
    ap.add_argument('--tile', type=int, default=1024)
    ap.add_argument('--stride', type=int, default=824)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--jpg', type=int, default=1)
    ap.add_argument('--yolo', type=int, default=1)
    ap.add_argument('--min-keep', type=float, default=0.5, help='裁切后至少保留多少面积')
    ap.add_argument('--min-side', type=float, default=2.0)
    ap.add_argument('--yolo-root', default=None, help='合并成 ultralytics 目录（images/{train,val} + labels/...）')
    a = ap.parse_args()

    img_exts = ('.png', '.jpg', '.tif', '.tiff', '.bmp')

    for split in a.splits.split():
        # 兼容两种布局：src/<split>/{images,labelTxt} 或 src/<split>/{images,labels}
        cand = [osp.join(a.src, split, 'images'), osp.join(a.src, 'images', split)]
        img_dir = next((c for c in cand if osp.isdir(c)), None)
        if img_dir is None:
            print('[skip] %s: 找不到 images 目录' % split)
            continue
        import glob as _glob
        lab_cands = ([osp.join(a.src, split, 'labelTxt'), osp.join(a.src, split, 'labels')]
                     + sorted(_glob.glob(osp.join(a.src, split, 'labelTxt*')))
                     + sorted(_glob.glob(osp.join(a.src, split, 'labels*')))
                     + [osp.join(a.src, 'labelTxt', split)])
        lab_dir = next((c for c in lab_cands if osp.isdir(c)), None)
        out_root = osp.join(a.out, split)
        names = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(img_exts)])
        print('[%s] %d 张大图, img_dir=%s, lab_dir=%s' % (split, len(names), img_dir, lab_dir))
        tasks = [(n, osp.join(img_dir, n),
                  osp.join(lab_dir, osp.splitext(n)[0] + '.txt') if lab_dir else '',
                  out_root, a.tile, a.stride, bool(a.jpg), a.min_keep, a.min_side) for n in names]
        results = []
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for i, r in enumerate(ex.map(do_image, tasks)):
                results.append(r)
                if (i + 1) % 100 == 0:
                    print('  %d/%d 已切 %d tile' % (i + 1, len(tasks),
                                                   sum(x['n_tile'] for x in results)), flush=True)

        # COCO 风格 rbox json（与 gzda_v3_human_del 完全同构）
        cls_ids = {c: i for i, c in enumerate(DOTA_CLASSES)}
        images, anns, aid = [], [], 1
        for r in results:
            for t in r['recs']:
                images.append(dict(id=len(images) + 1, file_name=t['tile'], width=t['w'], height=t['h'],
                                   source_scene=r['name']))
                iid = len(images)
                for an in t['anns']:
                    images_id = iid
                    poly = [v for xy in an['poly'] for v in xy]
                    anns.append(dict(id=aid, image_id=images_id, category_id=cls_ids[an['cls']],
                                     iscrowd=0, segmentation=[poly], bbox=an['rbox'],
                                     area=an['rbox'][2] * an['rbox'][3],
                                     difficult=an['diff'], keep_ratio=an['keep']))
                    aid += 1
        meta = dict(info=dict(description='DOTA prepared (rbox 5-tuple in bbox)', version='dota'),
                    licenses=[], categories=[dict(id=i, name=c, supercategory=c)
                                             for c, i in cls_ids.items()],
                    images=images, annotations=anns)
        os.makedirs(out_root, exist_ok=True)
        jp = osp.join(out_root, 'instances_%s_rbox.json' % split)
        json.dump(meta, open(jp, 'w'))
        print('[%s] tile %d, 框 %d -> %s' % (split, len(images), len(anns), jp))

    if a.yolo_root:
        import yaml, shutil
        splits = a.splits.split()
        for sp in splits:
            src_i = osp.join(a.out, sp, 'images')
            src_l = osp.join(a.out, sp, 'labelTxt')
            if not osp.isdir(src_i) or not osp.isdir(src_l):
                continue
            di = osp.join(a.yolo_root, 'images', sp)
            dl = osp.join(a.yolo_root, 'labels', sp)
            os.makedirs(di, exist_ok=True)
            os.makedirs(dl, exist_ok=True)
            n_i = n_l = 0
            for f in os.listdir(src_i):
                stem = osp.splitext(f)[0]
                if not osp.exists(osp.join(src_l, stem + '.txt')):
                    continue
                dst = osp.join(di, f)
                if not osp.exists(dst):
                    os.symlink(osp.join(src_i, f), dst)
                n_i += 1
                dstl = osp.join(dl, stem + '.txt')
                if not osp.exists(dstl):
                    os.symlink(osp.join(src_l, stem + '.txt'), dstl)
                n_l += 1
            print('[yolo-root] %s: %d 图 / %d 标签' % (sp, n_i, n_l))
        yml = dict(path=osp.abspath(a.yolo_root), train='images/train', val='images/val',
                   names={i: c for i, c in enumerate(DOTA_CLASSES)})
        yaml.safe_dump(yml, open(osp.join(a.yolo_root, 'data.yaml'), 'w'), allow_unicode=True)
        print('[yolo-root] data.yaml -> %s' % osp.join(a.yolo_root, 'data.yaml'))
        return

    if a.yolo:
        import yaml
        for split in a.splits.split():
            out_root = osp.join(a.out, split)
            lab_dir = osp.join(out_root, 'labelTxt')
            if not osp.isdir(lab_dir):
                continue
            yd = osp.join(out_root, 'yolo')
            os.makedirs(osp.join(yd, 'labels'), exist_ok=True)
            n = 0
            for f in os.listdir(lab_dir):
                src = osp.join(lab_dir, f)
                lines = []
                for poly, cls, diff in read_label(src):
                    q = poly.reshape(-1) / a.tile
                    lines.append('%d ' % DOTA_CLASSES.index(cls) + ' '.join('%.6f' % v for v in q))
                if lines:
                    open(osp.join(yd, 'labels', f), 'w').write('\n'.join(lines) + '\n')
                    n += 1
            yml = dict(path=osp.join(out_root, 'images'), train='images', val='images',
                       names={i: c for i, c in enumerate(DOTA_CLASSES)})
            yaml.safe_dump(yml, open(osp.join(yd, 'data.yaml'), 'w'), allow_unicode=True)
            print('[%s] YOLO-OBB 标签 %d 个 -> %s' % (split, n, yd))


if __name__ == '__main__':
    main()
