"""盘点 OBB/分割 预测产物（json/jsonl），只扫定向根目录，避免 NFS 全盘 find。

输出: /data1/wzh26/code_obb/audit/artifacts.json
"""
import json
import os
import sys
import time

ROOTS = [
    ('/data1/wzh26/vectorllm_v3_obb/output', 3),
    ('/data1/wzh26/data/gzda_v3_eval', 2),
    ('/data1/wzh26/data/gzda_v3_human_del/coco', 1),
    ('/data1/wzh26/data/gzda_v3_human_del/annotations', 1),
    ('/data1/wzh26/data/gzda_v3_fmt', 3),
    ('/data1/wzh26/runs', 4),
    ('/data1/wzh26/code/Strip-R-CNN/work_dirs', 3),
    ('/data1/wzh26/code/RiO-DETR', 4),
    ('/data1/wzh26/code/RiO-DETRv2', 4),
    ('/data1/wzh26/code/Co-DETR', 4),
    ('/data1/wzh26/code/Dome-DETR', 4),
    ('/data1/wzh26/code/PKINet', 4),
    ('/data1/wzh26/code/vecrot/runs', 4),
    ('/data1/wzh26/code/yolo26_obb_gzda', 5),
    ('/data1/wzh26/code/detect-speedup', 4),
]

SKIP_DIRS = {'.git', '__pycache__', 'node_modules', '.cache', 'images', 'img', 'jpg', 'tif'}


def walk(root, maxdepth):
    base_depth = root.rstrip('/').count('/')
    out = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        depth = dirpath.rstrip('/').count('/') - base_depth
        if depth >= maxdepth:
            dirnames[:] = []
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if fn.endswith('.json') or fn.endswith('.jsonl'):
                p = os.path.join(dirpath, fn)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                if st.st_size < 1024:      # 配置类小 json 先不管
                    continue
                out.append((p, st.st_size, int(st.st_mtime)))
    return out


def main():
    rows = []
    t0 = time.time()
    for root, depth in ROOTS:
        if not os.path.isdir(root):
            print('[miss] %s' % root, flush=True)
            continue
        t = time.time()
        files = walk(root, depth)
        for p, sz, mt in files:
            rows.append(dict(path=p, size=sz, mtime=mt))
        print('[scan] %-55s %3d files  %.1fs' % (root, len(files), time.time() - t), flush=True)
    rows.sort(key=lambda r: -r['size'])
    out = '/data1/wzh26/code_obb/audit/artifacts.json'
    with open(out, 'w') as f:
        json.dump(rows, f, indent=1)
    print('total %d files -> %s  (%.1fs)' % (len(rows), out, time.time() - t0))
    for r in rows[:60]:
        print('%8.1fMB  %s  %s' % (r['size'] / 1e6, time.strftime('%m-%d %H:%M', time.localtime(r['mtime'])), r['path']))


if __name__ == '__main__':
    sys.exit(main())
