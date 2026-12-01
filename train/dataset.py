"""精修器训练用的样本数据集：按 tile 读图 + 导出好的投票参考框 b / 匹配目标 t。

导出的每条记录（每 tile 一条）：
    b     : (K,5) 投票参考框（canonical le90）
    s     : (K,) 分数
    t     : (K,5) 匹配到的 GT，未匹配为 None（训练时用 valid 掩码）
    iou   : (K,)
同一 tile 的图只读一次（jpg 快读副本优先）。
"""
from __future__ import annotations

import glob
import json
import os
import os.path as osp

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

JPG_DIR = os.environ.get('REFINER_IMG_DIR',
                         '/data1/wzh26/data/gzda_v3_human_del_jpg/images/train')
TIF_DIR = os.environ.get('REFINER_IMG_DIR_TIF',
                         '/data1/wzh26/data/gzda_v3_human_del/images/train')


def img_path(tile, dirs=None):
    base = osp.splitext(tile)[0]
    cand = dirs or ((JPG_DIR, '.jpg'), (TIF_DIR, '.tif'))
    for d, ext in cand:
        p = osp.join(d, base + ext)
        if osp.exists(p):
            return p
    raise FileNotFoundError(tile)


class RefineDataset(Dataset):
    def __init__(self, shard_dir, min_score=0.3, min_iou=0.3, chunk=48):
        self.recs = []
        for f in sorted(glob.glob(osp.join(shard_dir, 'shard_*.jsonl'))):
            with open(f) as fh:
                for line in fh:
                    r = json.loads(line)
                    if len(r['b']) == 0:
                        continue
                    self.recs.append(r)
        self.min_score = min_score
        self.min_iou = min_iou
        self.chunk = chunk

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        rgb = np.asarray(Image.open(img_path(r['tile'])).convert('RGB'))
        b = np.asarray(r['b'], np.float32)
        s = np.asarray(r['s'], np.float32)
        iou = np.asarray(r['iou'], np.float32)
        t = np.zeros_like(b)
        valid = np.zeros(len(b), bool)
        for k, tv in enumerate(r['t']):
            if tv is not None:
                t[k] = np.asarray(tv, np.float32)
                valid[k] = iou[k] >= self.min_iou
        keep = s >= self.min_score
        if keep.sum() == 0:
            keep[:] = True
        return dict(rgb=torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float() / 255.0,
                    b=torch.from_numpy(b[keep]), s=torch.from_numpy(s[keep]),
                    t=torch.from_numpy(t[keep]), valid=torch.from_numpy(valid[keep]),
                    frame=tuple(r['frame']))


def collate(items):
    return items          # 每 tile 图尺寸不同，按 tile 循环
