# CODE_MAP — PEAR + RoK 代码地图与审查要点

> 目的：让外部审查者（人或模型）在不了解上下文的情况下，快速定位每个文件的**契约、关键假设、可疑处**。
> 仓库根：`/data1/wzh26/code_obb/`（下称 `$R`）。所有 Python 入口都 `sys.path.insert(0, '$R')`。

---

## 0. 一段话概述

我们做的是**检测器输出端的旋转框（OBB）精修器**，挂在任何检测器的**原生最终 NMS 之后**，
不修改检测器内部结构。模块叫 **PEAR**（Post-nms Edge-Aware Refiner），策略叫 **RoK**（Refine-or-Keep）。

- 输入：`(RGB 原图, boxes[N,5], scores, classes, keep[K], limit, nms_threshold)`
- 输出：`[min(K,limit), 5]`，**框数/顺序/类别/分数全部不变**，无二次 NMS
- 参数：13,148（2 分量）/ 13,165（3 分量可弃权）
- 关键性质：3 分量版本的增益 `g=(0,0,0)` 时输出**精确等于输入**（可弃权）

评测数据集：**DOTA-v1.0**（1024 切块，15 类）。检测器：YOLO26n-OBB、YOLO26s-OBB、Oriented R-CNN R50（全部冻结）。

---

## 1. 目录与文件契约

### 1.1 模块本体（来自冻结交付包，**只读**，不要改）

| 路径 | 契约 | 备注 |
|---|---|---|
| `$R/module/V9_stats_release/eps_refiner_v9/module.py` | `V9Refiner(fast=False)`、`load_refiner(seed, device, fast, checkpoint)` | 2 分量版，354 参数策略头 |
| `.../deploy.py` | `voting_coordinates(boxes, scores, classes, keep, limit, nms_iou) -> b[N,5]` | **投票**：按"第一个抑制者"归属取被抑制同类框，`score×IoU` 加权，最多 8 个；θ 用 2θ 循环均值 |
| `.../refiner.py` | `profiles(rgb, boxes)`、`BoxRefiner.logits(p,b)`、`project(logits,b)`、`layout/labels` | **边界探针**：每边 7 条 × 17 点；`logits` 形状 `(N,4,7,18)`（17 个位置 bin + 1 个 miss） |
| `.../evidence8.py` | `features(b,r,logits) -> (N,19)`、`apply_gains(b,r,g2)`、`Gains` | 19 维证据：`f0=‖log(w/h)‖, f1=mean log size, f2=位移, f3=尺寸变化, f4=‖Δθ‖, f5=命中率, f6=full likelihood, f7..f18=4 组似然对比(mean/min/rms)` |
| `.../policy9.py` | `statistics(logits) -> (N,12)`、`inputs9(...)`、`Refiner(kind='stats')` | 12 维逐边统计（每边 peak/entropy/hit） |

**已知缺陷（我们据此做了修复，见 1.2）**：`apply_gains` 的 θ **恒取 `r[:,4]`**，不受 g 控制；`g ∈ [0.5,1.5]` 无法到 0 → **结构上无法弃权**。
数值证据：`g=(0,0)` 时中心/尺寸回到 b，但角度偏 **2.1614 rad**。

### 1.2 我们的扩展（**这是要审查的重点**）

| 文件 | 契约 | 关键实现点 / 风险 |
|---|---|---|
| `$R/train/gains3.py` | `Gains3(n=19, blend=1.0, init_bias=-6.0)`、`apply_gains3(b,r,g3)`、`V9Refiner3`、`load_refiner3(checkpoint, init_from)` | `g = 1 + blend*(2σ−1)`；blend=1 → g∈[0,2]；`g=0` 精确恒等；θ 沿 `wrap(Δθ,π)` 插值。**风险**：`set_init_gain` 里 σ 反解 `σ=(g−1+blend)/(2·blend)`；边界在 g=0 时 σ=0 需要 bias=−inf（用 −12 近似） |
| `$R/train/losses3.py` | `step_loss3(model, item, w_policy)`、`policy_target3(b,r,t,valid,soft)`、`action_grid` | 动作网格 g∈{0,0.5,1,1.5}³=64 个动作；软目标=softmax(IoU/temp) 加权期望增益；BCE 到 σ 空间（σ=g/2） |
| `$R/train/rok.py` | `apply_rok`、`scale_gain(g,λ,κ)`、`set_component_priority`、`rok_arms`、`ARMS` | `scale_gain`：`g' = 1 + κ(λ·g − 1)`，λ=0 → 恒等。**风险**：λ 语义必须与外部 `b + λ·(out−b)` 完全等价（已验证） |
| `$R/train/dataset.py` | `RefineDataset(shard_dir)`、`img_path(tile, dirs)` | 读导出 shard；三类字段 `b/s/l/t/iou` |
| `$R/train/train_refiner.py` | 训练循环（`--gain-dim {2,3}`、`--freeze-encoder`、`--soft-target`、`--init-gain`） | 检测器冻结，只训精修器；`--init` 只热启 boundary 网络（12,794） |
| `$R/train/export_samples.py` | mmrotate 宿主 → shard（捕获原生 NMS） | 同类匹配（`glab==sl`） |
| `$R/train/export_samples_from_jsonl.py` | YOLO/DETR 宿主 jsonl → ENR → shard | **支持 `--start/--limit/--tag` 并行切片** |
| `$R/train/export_samples_mmrotate_native.py` | 原生 keep jsonl → shard | 用真实 keep（不重建） |
| `$R/module/pear/__init__.py` | 对外别名 `load_pear` / `load_pear_rok` / `PEARRefiner(3)` | 纯 shim，不改数值 |

### 1.3 数据与评测

| 文件 | 契约 | 风险 |
|---|---|---|
| `$R/obbdata/canonical.py` | `to_canonical/from_canonical`（le90）、`obb_iou_matrix`（shapely 向量化 + Sutherland–Hodgman 兜底）、**`obb_iou_matrix_pre`**（HBB 预筛） | **`obb_iou_matrix_pre` 的外接矩形必须用旋转后真实跨度** `hx=|w/2·cosθ|+|h/2·sinθ|`；用 w/2 会漏掉真实重叠（我们踩过这个坑，误差 0.24 IoU）。预筛 tau=0.02 → 与全对计算最大差 ~9e-3 |
| `$R/obbdata/reader.py` | 9 种格式嗅探；`load_gt_as_file_name`；GT 项含 `rbox` 与 **`labels`**（category_id） | `bbox` 优先 `rbox5`；类别 id 与数据集必须同序 |
| `$R/obbdata/writer.py` | `write_coco_results`（**单个 JSON 数组**，不是 jsonl！）、`write_ours_jsonl` | 扩展名必须是 `.json`，命名 `.jsonl` 会被 reader 误判 |
| `$R/eval/obb_ap.py` | `evaluate(gt, pred, score_thr, multiclass='auto')` | 多类：按类别分别匹配再平均；**GT 必须子集化到"实际有预测的图"**，否则召回被稀释（我们踩过：mAP 0.045 → 0.63） |
| `$R/eval/simple_ap.py` | `ap_at(gt_map, det_map, thr)` | 单类快速 AP |
| `$R/tools/host_yolo_eval.py` | YOLO 宿主多臂评测（ENR + 投票 + 各臂 + DR/HPR） | 支持 `--mag-gates`、`--side-gates` |
| `$R/tools/host_native_eval.py` | mmrotate 宿主（原生 keep）多臂评测 | 同上 |
| `$R/tools/fast_eval.py` | **两段式**：`cache`（多进程缓存 b/r/证据/GT 匹配）+ `eval`（各臂纯 numpy） | 新写，未做大规模回归验证 |
| `$R/tools/host_mmrotate_e2e.py` | Strip R-CNN 端到端（gzda，历史） | 不再维护 |
| `$R/tools/host_detr_e2e.py` | RiO-DETRv2（gzda，历史） | 不再维护 |
| `$R/hook/bundle.py` | `PostNMSBundle(boxes,scores,labels,keep,nms_iou,frame)`、`hard_nms_rotated`、`bundle_from_pool` | `hard_nms_rotated` 已改为 HBB 预筛（17.6s → 0.007s/300 框） |
| `$R/hook/adapters.py` | `capture_mmrotate0x`、`enr_from_ultralytics`、`enr_from_detr` | ENR = 从候选池重建原生 NMS 记录 |
| `$R/tools/mmrotate_dump.py` | mmrotate 1.x 宿主 → 扁平候选池 jsonl | **风险**：`scores` 是 `(N, C)` 多类矩阵，需按 `n*C+c` 扁平化；末列可能是背景 |
| `$R/tools/dump_to_yolo_jsonl.py` | 候选池 → yolo 格式；**类别置换** `perm=0,3,8,6,10,9,1,4,5,2,13,12,7,14,11` | **风险**：置换表来自 mmrotate `DOTADataset.CLASSES` 顺序（与官方 DOTA 不同），写死在此 |
| `$R/tools/dota_prepare.py` | DOTA 大图切块 → DOTA txt + COCO rbox json + YOLO | labelTxt 必须**恰好 4 点**、**无 header**（mmrotate 1.x 不跳 header） |
| `$R/tools/bootstrap_dota.py` | 按 tile 配对 bootstrap | 结果对 `score_thr` 敏感 |
| `$R/tools/half_split_calibrate.py` | A 半选臂 / B 半验收 | — |

---

## 2. 数据格式约定（最容易出错的地方）

```python
# 框（canonical le90，弧度）
box = [cx, cy, w, h, theta]      # w >= h, theta ∈ (-pi/2, pi/2]
# 导出的精修器样本（每 tile 一行 jsonl）
{"tile": "P0000__0___0.jpg", "frame": [1024,1024], "nms_iou": 0.1,
 "b": [[cx,cy,w,h,th], ...],     # 投票后的参考框
 "s": [score, ...], "l": [class_id, ...],
 "t": [[cx,cy,w,h,th] | null],   # 同类匹配到的 GT（IoU>=0.1），否则 null
 "iou": [float, ...]}
# 各臂增益
out = b + g ⊙ (r − b)            # g∈[0,2]^3（中心/尺寸/朝向），g=0 → out=b
```

**类别顺序陷阱**：官方 DOTA 顺序 `plane, ship, storage-tank, baseball-diamond, tennis-court, basketball-court, ground-track-field, harbor, bridge, large-vehicle, small-vehicle, helicopter, roundabout, soccer-ball-field, swimming-pool`；
mmrotate `DOTADataset.CLASSES` 是 `plane, baseball-diamond, bridge, ground-track-field, small-vehicle, large-vehicle, ship, tennis-court, basketball-court, storage-tank, soccer-ball-field, roundabout, harbor, swimming-pool, helicopter`（**不同**）。

---

## 3. 评测协议（复现重点）

```bash
# 1) 造数据
python tools/dota_prepare.py --src <DOTA/v1.0> --out <prepared> --splits "train val" --tile 1024 --stride 824 --workers 16
python tools/dota_to_yolo.py  --prepared <prepared> --root <yolo_root>

# 2) 检测器推理 → 候选池
python tools/yolo_dump.py --weights <best.pt> --img-dir <tiles> --out <dump> --conf 0.01

# 3) 导出精修器样本（ENR + 投票 + 同类匹配）
python train/export_samples_from_jsonl.py --pred <dump>/predictions.jsonl --ann <gt.json> --out <shards> --group-iou 0.1 --max-num 300

# 4) 训练（检测器冻结）
python train/train_refiner.py --shard-dir <shards> --steps 3000 --gain-dim 3 --freeze-encoder 0 \
    --init module/pear/weights/pear_101.pth --init-gain 0 --out <ckpt>

# 5) 评测（多臂 + DR/HPR）
python tools/host_yolo_eval.py --pred <val_dump>/predictions.jsonl --ann <val_gt.json> --img-dir <val_tiles> \
    --ckpt2 "" --ckpt3 <ckpt> --lams 0.25 --mag-gates "0.02,0.02,0.05;0.05,0.05,0.05" --max-num 300 --out <eval_out>

# 6) 显著性
python tools/bootstrap_dota.py --gt <eval_out>/gt_subset.json --a <eval_out>/pred_identity.json --b <eval_out>/pred_rok.json --iters 300
```

**判据（预注册）**：`ΔmAP50/mAP75` 的 95% CI 下界 ≥ 0；稳定性 `DR ≤ 5%`、`HPR ≥ 95%`。不达标则退回 `identity`（不插）。

---

## 4. 当前结果（DOTA-v1.0，15 类）

| 宿主 | identity | 最优臂 | ΔmAP50 | ΔmAP75 | 备注 |
|---|---|---|---|---|---|
| YOLO26n-OBB | 0.5006/0.2923 | RoK 全强度 | +0.24 | +0.71 | bootstrap 胜率 100% |
| YOLO26s-OBB | 0.6720/0.4433 | MG(0.02)+λ0.25 | +0.13 | +0.15 | AP75 胜率 100%，AP50 p=0.25 |
| Oriented R-CNN R50 | 0.6162/0.3411 | **待出** | — | — | 臂对比评测重写中 |

---

## 5. 我最希望被查的地方（按优先级）

1. **`apply_gains3` 的 θ 插值**：`b_θ + g_θ·wrap(r_θ−b_θ, π)` 是否严格等价于"g=1 → r"（mod π 差是否被下游 canonical 化吃掉）。
2. **动作网格目标一致性**：`policy_target3` 用 64 个动作网格算 IoU 选最优动作，再转成 σ 目标（σ=g/2）——`temp` 软化的偏差有多大？是否应改成 hard argmax + CE？
3. **`obb_iou_matrix_pre` 的正确性**：预筛 tau 会不会在极端细长框（w/h>20、θ≈90°）下漏掉真实重叠？目前的数值验证只用了随机框。
4. **`hard_nms_rotated` 与 mmrotate `multiclass_nms_rotated` 的等价性**：贪心顺序、同分处理、`max_num` 截断是否一致。
5. **训练/推理分布一致性**：导出样本时用 `--group-iou 0.1 --max-num 300`，评测必须用同一组参数（否则投票邻域变了，收益会消失——我们在 gzda 上见过 +0.34 IoU 掉到 ~0）。
6. **AP 实现**：`eval/obb_ap.py` 的多类 AP 是我自己写的（按类贪心匹配 + 101 点插值？实际用的是逐步累积），与 COCO/DOTA 官方 devkit 的差异需要确认。
7. **类别置换表**写死在 `dump_to_yolo_jsonl.py`，换数据集/换 mmrotate 版本会静默出错。
8. **`fast_eval.py`** 是新写的两段式评测，尚未与 `host_yolo_eval.py` 做交叉验证（同一 checkpoint 两条路径的 mAP 应完全一致）。

---

## 6. 复现要求

- 环境：`/home/wzh26/anaconda3/envs/openmmlab/bin/python`（torch 2.0.1 + mmcv 2.0.1，跑模块/训练/评测）；
  mmrotate 1.x 宿主推理需 `/home/wzh26/anaconda3/envs/p2pformer/bin/python` + `PYTHONPATH=/data1/wzh26/code/PKINet`。
- 单测：`python tests/test_gains3.py`、`python tests/test_pear_rok.py`（应全 PASS）。
- 所有数字都来自 `gt_subset.json` 口径（GT 只含实际有预测的图）。
