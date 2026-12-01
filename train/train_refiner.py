"""训练 V9 精修器（检测器冻结）。默认只训 354 参数控制头，可选全量 13,148。

用法（openmmlab 环境，gpu5:0）：
  CUDA_VISIBLE_DEVICES=0 python train/train_refiner.py \
      --shard-dir work_dirs/refiner_train --steps 2000 --freeze-encoder \
      --out work_dirs/refiner_ckpt/policy_only.pth
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, '/data1/wzh26/code_obb')
sys.path.insert(0, '/data1/wzh26/code_obb/module/V9_stats_release')

from eps_refiner_v9 import V9Refiner                    # noqa: E402
from train.gains3 import V9Refiner3, load_refiner3       # noqa: E402
from train.dataset import RefineDataset, collate       # noqa: E402
from train.losses import step_loss                     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard-dir', default='/data1/wzh26/code_obb/work_dirs/refiner_train')
    ap.add_argument('--init', default=None, help='从已有 ckpt 初始化（如 v9_stats_101.pth）')
    ap.add_argument('--gain-dim', type=int, default=2, choices=[2, 3],
                    help='2=原模块(354)；3=可弃权三分量(371，g∈[0,2])')
    ap.add_argument('--init-gain', type=float, default=0.0,
                    help='三分量模式的初始增益：0=恒等（安全），1=纯几何读出')
    ap.add_argument('--soft-target', type=int, default=1)
    ap.add_argument('--out', default='/data1/wzh26/code_obb/work_dirs/refiner_ckpt/train.pth')
    ap.add_argument('--steps', type=int, default=500)
    ap.add_argument('--batch-tiles', type=int, default=4)
    ap.add_argument('--lr-head', type=float, default=3e-4)
    ap.add_argument('--lr-enc', type=float, default=3e-5)
    ap.add_argument('--w-policy', type=float, default=0.5)
    ap.add_argument('--freeze-encoder', type=int, default=1)
    ap.add_argument('--min-score', type=float, default=0.3)
    ap.add_argument('--min-iou', type=float, default=0.3)
    ap.add_argument('--log-every', type=int, default=10)
    ap.add_argument('--save-every', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    ds = RefineDataset(a.shard_dir, min_score=a.min_score, min_iou=a.min_iou)
    print('[data] %d tiles, %d 框' % (len(ds), sum(len(r['b']) for r in ds.recs)), flush=True)
    if len(ds) == 0:
        raise SystemExit('没有样本，先跑 train/export_samples.py')

    if a.gain_dim == 3:
        model = V9Refiner3(init_bias=-6.0)
        if a.init:
            load_refiner3(init_from=a.init)          # 只拷 boundary 网络
            import torch as _T
            sd = _T.load(a.init, map_location='cpu', weights_only=True)
            ih = {k[len('image_head.'):]: v for k, v in sd.items() if k.startswith('image_head.')}
            model.image_head.load_state_dict(ih, strict=True)
            print('[init] boundary 从 %s，policy 从零' % a.init, flush=True)
        if a.init_gain != 0.0:
            model.policy.set_init_gain(a.init_gain)
        print('[gain3] 三分量、blend=%.2f、初始增益 %.2f' %
              (float(model.policy.blend), a.init_gain), flush=True)
        from train.losses3 import step_loss3
        step_fn = lambda m, it: step_loss3(m, it, w_policy=a.w_policy, soft=bool(a.soft_target))
    else:
        model = V9Refiner(fast=False)
        if a.init:
            sd = torch.load(a.init, map_location='cpu', weights_only=True)
            model.load_state_dict(sd, strict=True)
            print('[init] from %s' % a.init, flush=True)
        from train.losses import step_loss
        step_fn = lambda m, it: step_loss(m, it, w_policy=a.w_policy)
    model = model.to(dev)
    if a.freeze_encoder:
        for p in model.image_head.parameters():
            p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{'params': [p for p in model.policy.parameters() if p.requires_grad],
                              'lr': a.lr_head},
                             {'params': [p for p in model.image_head.parameters() if p.requires_grad],
                              'lr': a.lr_enc}], weight_decay=1e-4) if not a.freeze_encoder else \
        torch.optim.AdamW(params, lr=a.lr_head, weight_decay=1e-4)
    print('[opt] 可训练参数 %d / 总 %d' % (sum(p.numel() for p in params),
                                          sum(p.numel() for p in model.parameters())), flush=True)

    order = torch.randperm(len(ds)).tolist()
    ptr = 0
    t0 = time.time()
    hist = []
    for step in range(1, a.steps + 1):
        model.train()
        tiles = []
        for _ in range(a.batch_tiles):
            if ptr >= len(order):
                order = torch.randperm(len(ds)).tolist()
                ptr = 0
            tiles.append(ds[order[ptr]])
            ptr += 1
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        stats = dict(n_boxes=0, n_hit=0, boundary=0.0, policy=0.0)
        for it in collate(tiles):
            loss, st = step_fn(model, it)
            tot = tot + loss
            for k in stats:
                stats[k] += st[k]
        tot = tot / max(len(tiles), 1)
        tot.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % a.log_every == 0:
            rec = dict(step=step, loss=round(float(tot.item()), 4),
                       boundary=round(stats['boundary'] / len(tiles), 4),
                       policy=round(stats['policy'] / len(tiles), 4),
                       n_boxes=int(stats['n_boxes']), n_hit=int(stats['n_hit']),
                       sec=round(time.time() - t0, 1))
            hist.append(rec)
            print(json.dumps(rec), flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save(model.state_dict(), a.out)
            print('[save] %s (step %d)' % (a.out, step), flush=True)
    json.dump(dict(args=vars(a), hist=hist), open(a.out + '.log.json', 'w'), indent=1)
    print('[done] %s' % a.out)


if __name__ == '__main__':
    main()
