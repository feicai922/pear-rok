"""第三个真实宿主：RiO-DETRv2（DETR 系，NMS-free，θ∈[0,π)）。CPU 可跑。

postprocessor 输出每图 (labels(300), boxes(300,5) 原图像素, scores(300))；
DETR 没有 NMS，所以按 hook/adapters.enr_from_detr 用分组阈值重建 keep。
用法（riodetr 环境）：
  cd /data1/wzh26/code/RiO-DETRv2 && PYTHONPATH= <py> /data1/wzh26/code_obb/tools/host_detr_e2e.py --n 24
"""
import argparse, json, os, sys, time
import numpy as np
import torch
from PIL import Image

REPO = '/data1/wzh26/code/RiO-DETRv2'
sys.path.insert(0, REPO)
sys.path.insert(0, '/data1/wzh26/code_obb')
from engine.core import YAMLConfig                       # noqa: E402

# riodetr 环境没有 mmcv：给 V9 的投票路径补一个等价的 box_iou_rotated（aligned 语义）
import types                                              # noqa: E402
try:
    import mmcv.ops  # noqa: F401
except Exception:
    from obbdata.canonical import corners as _corners
    import shapely as _shp
    def _pair_iou(A, B):
        pa = _shp.polygons(_corners(A)); pb = _shp.polygons(_corners(B))
        inter = _shp.area(_shp.intersection(pa, pb))          # 逐元素 (n,)
        aa = A[:, 2] * A[:, 3]; ab = B[:, 2] * B[:, 3]
        return inter / np.maximum(aa + ab - inter, 1e-12)
    def _box_iou_rotated(a, b, aligned=False, **kw):
        A = np.ascontiguousarray(a.detach().cpu().numpy().astype(np.float64).reshape(-1, 5))
        B = np.ascontiguousarray(b.detach().cpu().numpy().astype(np.float64).reshape(-1, 5))
        if aligned:                                            # 逐元素，绝不展开 n×n
            m = _pair_iou(A, B)[:, None]
        else:
            from obbdata.canonical import obb_iou_matrix as _iom
            m = _iom(A, B)
        return torch.from_numpy(np.ascontiguousarray(m)).to(a.dtype).to(a.device)
    _m = types.ModuleType('mmcv'); _o = types.ModuleType('mmcv.ops')
    _o.box_iou_rotated = _box_iou_rotated; _m.ops = _o
    sys.modules['mmcv'] = _m; sys.modules['mmcv.ops'] = _o
from obbdata import reader                               # noqa: E402
from obbdata.writer import write_canonical_npz           # noqa: E402
from hook.adapters import enr_from_detr                  # noqa: E402
from hook.v9_insert import V9Inserter, SafetyPolicy      # noqa: E402
from hook.v9_knobs import stage1, stage2                 # noqa: E402
from eval.simple_ap import ap_at, best_iou               # noqa: E402

GT = '/data1/wzh26/data/gzda_v3_human_del/annotations/instances_test_rbox.json'
IMGD = '/data1/wzh26/data/gzda_v3_human_del/images/test/%s'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default='/data1/wzh26/code_obb/work_dirs/host_detr/subset.yml')
    ap.add_argument('--ckpt', default=f'{REPO}/outputs/riov2_hgnetv2_x_gzda_12e/checkpoint0011.pth')
    ap.add_argument('--n', type=int, default=24)
    ap.add_argument('--thr', type=float, default=0.3)
    ap.add_argument('--group-iou', type=float, default=0.1)
    ap.add_argument('--lams', default='0.25,1.0')
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--out', default='/data1/wzh26/code_obb/work_dirs/host_detr')
    a = ap.parse_args()
    lams = [float(x) for x in a.lams.split(',')]
    os.makedirs(a.out, exist_ok=True)

    cfg = YAMLConfig(a.cfg)
    model = cfg.model.to('cpu').eval()
    sd = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(sd['model'] if 'model' in sd else sd, strict=False)
    post = cfg.postprocessor
    dl = cfg.val_dataloader
    ins = V9Inserter(a.seed, device='cpu', fast=False, policy=SafetyPolicy(mode='off'))
    gt, _ = reader.load_gt_as_file_name(GT)

    arms = {}
    def add(sc, arm, k, b, s):
        arms.setdefault((sc, arm), {})[k] = np.concatenate(
            [np.asarray(b, np.float64).reshape(-1, 5), np.asarray(s, np.float64)[:, None]], 1)

    t0 = time.time()
    seen = 0
    with torch.no_grad():
        for samples, targets in dl:
            outs = model(samples)
            orig = torch.stack([t['orig_size'] for t in targets], 0)
            res = post(outs, orig)
            if seen == 0:
                t0_ = targets[0]
                print('[dbg] target keys:', list(t0_.keys()))
                print('[dbg] dataset attrs:', [x for x in dir(dl.dataset) if 'img' in x.lower() or 'file' in x.lower()][:8])
                print('[dbg] dataset.len:', len(dl.dataset))
                for kk, vv in t0_.items():
                    print('   ', kk, type(vv).__name__, (str(vv)[:80]))
            for t, r in zip(targets, res):
                if seen >= a.n:
                    break
                # 反查文件名：target 里没有就用数据集索引
                k = None
                idx_v = t.get('idx', t.get('image_id', -1))
                idx = int(idx_v.item()) if torch.is_tensor(idx_v) else int(idx_v)
                ids = getattr(dl.dataset, 'img_ids', [])
                if 0 <= idx < len(ids):
                    k = os.path.basename(str(ids[idx]))
                    if not os.path.splitext(k)[1]:
                        k = k + '.tif'
                if k is None:
                    seen += 1; continue
                boxes = r['boxes'].detach().cpu().numpy().astype(np.float64)
                scores = r['scores'].detach().cpu().numpy().astype(np.float64)
                labels = r['labels'].detach().cpu().numpy().astype(np.int64)
                rgb = np.asarray(Image.open(IMGD % k).convert('RGB'))
                H, W = rgb.shape[:2]
                g = gt[k]['rbox']
                keep30 = scores >= a.thr
                add('host', 'host_as_is', k, boxes[keep30], scores[keep30])
                bd = enr_from_detr(boxes, scores, labels, frame=(W, H), group_iou=a.group_iou,
                                   score_thr=a.thr, max_num=100)
                sb, ss, _ = bd.survivors()
                add('enr', 'identity', k, sb, ss)
                if len(sb):
                    st = stage1(ins, bd, rgb)
                    add('enr', 'vote', k, stage2(st, lam=0.0), ss)
                    for l in lams:
                        add('enr', 'lam%.2f' % l, k, stage2(st, lam=l, anchor=sb), ss)
                seen += 1
                print('  [tile %d] %s surv=%d' % (seen, k, len(sb)), flush=True)
            if seen >= a.n:
                break
    gt_sub = {k: gt[k]['rbox'] for k in arms.get(('enr', 'identity'), {})}
    rows = []
    for (sc, arm), dets in sorted(arms.items()):
        rows.append(dict(sc=sc, arm=arm, n=len(dets), boxes=int(sum(len(v) for v in dets.values())),
                         ap50=round(ap_at(gt_sub, dets, 0.5), 4), ap75=round(ap_at(gt_sub, dets, 0.75), 4)))
        if sc == 'enr':
            write_canonical_npz(os.path.join(a.out, 'arm_%s.npz' % arm),
                                [(k, k, v[:, :5], v[:, 5], np.zeros(len(v), np.int64), (1024, 1024))
                                 for k, v in dets.items()])
    res = dict(n_images=seen, thr=a.thr, group_iou=a.group_iou, ckpt=a.ckpt,
               elapsed_sec=round(time.time() - t0, 1), rows=rows)
    json.dump(res, open(os.path.join(a.out, 'summary.json'), 'w'), ensure_ascii=False, indent=1)
    print('\n%-4s %-10s %5s %7s %8s %8s' % ('sc', 'arm', 'n', 'boxes', 'AP50', 'AP75'))
    for r in rows:
        print('%-4s %-10s %5d %7d %8.4f %8.4f' % (r['sc'], r['arm'], r['n'], r['boxes'], r['ap50'], r['ap75']))


if __name__ == '__main__':
    main()
