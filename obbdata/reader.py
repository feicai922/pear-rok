"""把 workspace 里各种预测 JSON 读成一个统一结构（canonical rbox）。

已支持的格式（sniff 自动识别）：
  ours_jsonl        {file_name, source_scene?, n_gt?, n_pred?, predictions:[{rbox,poly,hbb,score}]}
  yolo_jsonl        {file_name, predictions:[{rbox,hbb,score}]}                       (无 poly / 无 n_pred)
  mmrotate_jsonl    {image, width, height, detections:[{category,score,rbox_xywha_rad,polygon_xy}]}
  det_jsonl         {image?, width?, height?, detections:[{category?,score,rbox_xywha_rad|rbox}]}
  coco_results      [{image_id, bbox(4|x1y1x2y2), score, category_id, segmentation?}]
  yolo_boxes        [{image_id(str), file_name, width, height, boxes:[{x1,y1,x2,y2,score,class_id,class_name}]}]
  bigimage_scene    {scene, width, height, score_thr, no_cls:{predictions:[...]}, with_cls:{predictions:[...]}}
  bigimage_vl       {scene, width, height, instances:[{score,rbox,hbb,polygon,box_corners}]}
  vectorllm_polys   {row, crop_tile, bbox_tile, score, polygon(>=4 pts), n_vertices}
  coco_gt           {images, annotations, categories}

统一单元 Item:
  key       图片唯一键（file_name / image_id / scene 等，保留原样）
  key_kind  'file_name' | 'image_id' | 'scene' | 'row'
  W, H      该单元坐标系尺寸（tile 或整景）
  rbox      (N,5) canonical le90 弧度
  scores    (N,)
  labels    (N,)  缺省 -1
  raw_conv  原始角度约定猜测
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .canonical import to_canonical

BOX_KEYS_5 = ('rbox', 'rbox_xywha_rad', 'rbox_xywha', 'rbox_rad')
POLY_KEYS = ('poly', 'polygon', 'polygon_xy', 'box_corners', 'segmentation')
SCORE_KEYS = ('score', 'conf', 'confidence')


def _first(d, keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _poly_to_rbox(poly, W, H):
    """多边形 -> canonical rbox（与 common.poly_to_rbox 同口径：clip 到图内后取最小外接矩形）。"""
    a = np.asarray(poly, np.float64).reshape(-1, 2)
    if len(a) < 3:
        return None
    a = a.copy()
    a[:, 0] = np.clip(a[:, 0], 0.0, W - 1e-3)
    a[:, 1] = np.clip(a[:, 1], 0.0, H - 1e-3)
    try:
        from shapely.geometry import Polygon
        r = Polygon(a).minimum_rotated_rectangle
        if r.is_empty or r.area <= 0:
            return None
        xs, ys = np.asarray(r.exterior.coords)[:4, 0], np.asarray(r.exterior.coords)[:4, 1]
    except Exception:
        return None
    e = np.stack([np.roll(xs, -1) - xs, np.roll(ys, -1) - ys], 1)
    lens = np.linalg.norm(e, axis=1)
    k = int(np.argmax(lens))
    w, h = lens[k], lens[(k + 1) % 4]
    th = math.atan2(e[k, 1], e[k, 0])
    cx, cy = xs.mean(), ys.mean()
    return to_canonical([[cx, cy, w, h, th]], 'unordered')[0]


def sniff(path):
    """返回 (format_id, confidence)。"""
    if path.endswith('.jsonl'):
        # 逐行读整行（一行的 json 可能远超 4KB）
        with open(path, encoding='utf-8', errors='ignore') as f:
            line = f.readline()
        try:
            o = json.loads(line)
        except Exception:
            return 'unknown', 0
        if 'detections' in o and ('rbox_xywha_rad' in json.dumps(o)[:400] or 'polygon_xy' in o):
            return 'mmrotate_jsonl', 0.9
        if 'row' in o and 'crop_tile' in o:
            return 'vectorllm_polys', 0.9
        if 'predictions' in o:
            p = (o['predictions'] or [{}])[0] if o.get('predictions') else {}
            if 'poly' in p:
                return 'ours_jsonl', 0.95
            return 'yolo_jsonl', 0.8
        if 'detections' in o:
            return 'det_jsonl', 0.7
        return 'unknown_jsonl', 0.2
    try:
        o = json.load(open(path))
    except Exception:
        return 'unknown', 0
    if isinstance(o, list):
        if not o:
            return 'empty_list', 0.5
        r = o[0]
        if 'boxes' in r and 'file_name' in r:
            return 'yolo_boxes', 0.95
        if 'image_id' in r:
            return 'coco_results', 0.9
        return 'unknown_list', 0.2
    if isinstance(o, dict):
        if 'images' in o and 'annotations' in o:
            return 'coco_gt', 0.95
        if 'instances' in o:
            return 'bigimage_vl', 0.9
        if 'no_cls' in o or 'with_cls' in o:
            return 'bigimage_scene', 0.9
        if 'detections' in o:
            return 'bigimage_scene', 0.7
        return 'unknown_dict', 0.2
    return 'unknown', 0


def _mk_item(key, key_kind, W, H, rbox, scores, labels):
    rbox = np.asarray(rbox, np.float64).reshape(-1, 5)
    return dict(key=key, key_kind=key_kind, W=W, H=H, rbox=rbox,
                scores=np.asarray(scores, np.float64).reshape(-1),
                labels=np.asarray(labels, np.float64).reshape(-1))


def _from_pred_list(plist):
    rbox, sc, lb = [], [], []
    conv_votes = {'unordered': 0, 'le90': 0}
    for p in plist:
        v = _first(p, BOX_KEYS_5)
        s = _first(p, SCORE_KEYS, 0.0)
        if isinstance(v, (list, tuple)) and len(v) == 5:
            r = [float(x) for x in v]
        else:
            pv = _first(p, ('poly', 'polygon', 'polygon_xy', 'box_corners'))
            r = None
            if pv is not None:
                r = _poly_to_rbox(pv, 1e9, 1e9)
                if r is not None:
                    r = list(r)
        if r is None:
            continue
        rbox.append(r)
        sc.append(float(s))
        lb.append(float(p.get('class_id', p.get('category_id', p.get('cls', -1)))))
        conv_votes['le90' if r[2] >= r[3] else 'unordered'] += 1
    conv = 'le90' if conv_votes['le90'] >= conv_votes['unordered'] else 'unordered'
    return rbox, sc, lb, conv


def load(path, max_records=None):
    """读成 {fmt, path, items:[Item], meta:{...}, notes:[...]}"""
    fmt, conf = sniff(path)
    out = dict(fmt=fmt, conf=conf, path=path, items=[], meta={}, notes=[])
    if fmt in ('ours_jsonl', 'yolo_jsonl', 'mmrotate_jsonl', 'vectorllm_polys', 'det_jsonl'):
        with open(path) as f:
            for i, line in enumerate(f):
                if max_records and i >= max_records:
                    break
                line = line.strip()
                if not line:
                    continue
                o = json.loads(line)
                if fmt == 'mmrotate_jsonl':
                    key = o.get('image')
                    W = o.get('width') or 1024
                    H = o.get('height') or 1024
                    plist = o.get('detections', [])
                    key_kind = 'scene' if isinstance(key, str) and key.endswith('.tif') is False else 'file_name'
                elif fmt == 'vectorllm_polys':
                    key = o.get('row')
                    W = H = None
                    plist = [o]
                    key_kind = 'row'
                elif fmt == 'det_jsonl':
                    key = o.get('image')
                    W = o.get('width') or 1024
                    H = o.get('height') or 1024
                    plist = o.get('detections', [])
                    key_kind = 'file_name'
                else:
                    key = o.get('file_name')
                    W = o.get('width') or 1024
                    H = o.get('height') or 1024
                    plist = o.get('predictions', [])
                    key_kind = 'file_name'
                rbox, sc, lb, conv = _from_pred_list(plist)
                out['items'].append(_mk_item(key, key_kind, W, H, rbox, sc, lb))
                out['meta'].setdefault('conv_votes', {})
                out['meta']['conv_votes'][conv] = out['meta']['conv_votes'].get(conv, 0) + 1
                if fmt == 'ours_jsonl' and 'n_pred' in o and o['n_pred'] != len(rbox):
                    out['notes'].append('%(k)s: n_pred=%(a)s 但实际解析出 %(b)s 个框' %
                                        dict(k=key, a=o['n_pred'], b=len(rbox)))
    elif fmt == 'coco_results':
        by = {}
        for r in json.load(open(path)):
            by.setdefault(r['image_id'], []).append(r)
        for k, plist in by.items():
            rbox, sc, lb = [], [], []
            for p in plist:
                r5 = p.get('rbox5') or p.get('rbox')
                bb = p.get('bbox')
                if isinstance(r5, (list, tuple)) and len(r5) == 5:   # 显式旋转框字段优先
                    r = list(map(float, r5))
                elif bb and len(bb) == 5:        # 本项目 rbox GT 风格：借用 bbox 放 5 元组
                    r = list(map(float, bb))
                elif bb and len(bb) == 4:
                    x, y, w, h = map(float, bb)
                    r = [x + w / 2, y + h / 2, w, h, 0.0]
                else:
                    continue
                rbox.append(r)
                sc.append(float(p.get('score', 0.0)))
                lb.append(float(p.get('category_id', -1)))
            rbox = to_canonical(rbox, 'unordered') if rbox else np.zeros((0, 5))
            out['items'].append(_mk_item(k, 'image_id', None, None, rbox, sc, lb))
    elif fmt == 'yolo_boxes':
        for o in json.load(open(path)):
            rbox, sc, lb = [], [], []
            for b in o.get('boxes', []):
                x1, y1, x2, y2 = b['x1'], b['y1'], b['x2'], b['y2']
                rbox.append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, 0.0])
                sc.append(float(b.get('score', 0)))
                lb.append(float(b.get('class_id', -1)))
            out['items'].append(_mk_item(o.get('file_name'), 'file_name', o.get('width'), o.get('height'),
                                        rbox, sc, lb))
    elif fmt in ('bigimage_scene', 'bigimage_vl'):
        o = json.load(open(path))
        W, H = o.get('width'), o.get('height')
        key = o.get('scene') or o.get('name')
        groups = {}
        if fmt == 'bigimage_vl':
            groups['instances'] = o.get('instances', [])
        else:
            for g in ('no_cls', 'with_cls'):
                if isinstance(o.get(g), dict):
                    groups[g] = o[g].get('predictions', [])
            if not groups and 'detections' in o:
                groups['detections'] = o['detections']
        for g, plist in groups.items():
            rbox, sc, lb, conv = _from_pred_list(plist)
            it = _mk_item(key, 'scene', W, H, rbox, sc, lb)
            it['group'] = g
            out['items'].append(it)
        out['meta']['scene_meta'] = {k: v for k, v in o.items()
                                     if isinstance(v, (int, float, str)) and k != 'instances'}
    elif fmt == 'coco_gt':
        o = json.load(open(path))
        anns = {}
        for a in o['annotations']:
            anns.setdefault(a['image_id'], []).append(a)
        for im in o['images']:
            al = anns.get(im['id'], [])
            rbox = []
            labs = []
            for a in al:
                bb = a.get('bbox')
                if bb and len(bb) == 5:
                    rbox.append(list(map(float, bb)))
                    labs.append(int(a.get('category_id', 0)))
                else:
                    seg = a.get('segmentation')
                    if isinstance(seg, list) and seg:
                        r = _poly_to_rbox(seg[0] if isinstance(seg[0], list) and len(seg[0]) > 2 else seg,
                                          im['width'], im['height'])
                        if r is not None:
                            rbox.append(list(r))
                            labs.append(int(a.get('category_id', 0)))
            rbox = to_canonical(rbox, 'le90') if rbox else np.zeros((0, 5))
            it = _mk_item(im['id'], 'image_id', im['width'], im['height'], rbox, [],
                          np.asarray(labs, np.int64) if len(rbox) else [])
            it['file_name'] = im['file_name']
            it['source_scene'] = im.get('source_scene')
            it['has_building'] = im.get('has_building')
            out['items'].append(it)
        out['meta']['categories'] = o.get('categories')
        out['meta']['info'] = o.get('info')
    else:
        out['notes'].append('unsupported format: %s' % fmt)
    return out


def index_by_file_name(ds):
    m = {}
    for it in ds['items']:
        if it['key_kind'] == 'file_name':
            m[it['key']] = it
    return m


def load_gt_as_file_name(path):
    """GT 统一索引到 file_name（唯一安全键）。"""
    ds = load(path)
    return {it['file_name']: it for it in ds['items']}, ds['meta']
