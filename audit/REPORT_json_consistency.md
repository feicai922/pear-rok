# OBB 跨模型 JSON 一致性审计（第一轮）

> 范围：workspace 内 8 个模型的 27 个预测/标注产物（tile 级 jsonl、大图整景 json、COCO results、DOTA txt、GT）。
> 工具：`code_obb/obbdata`（统一读取 + canonical 框约定）、`code_obb/eval/obb_ap.py`（统一 AP 尺子）、
> `code_obb/audit/*`（审计/探针脚本）。原始数据见 `audit/schema_report.json`、`audit/convention_report.json`、`audit/align_report.json`。

---

## 0. 一句话结论

**同一张图里的同一个框，在不同模型的 JSON 里是四种"方言" + 三种"刻度"，而且有三处会静默算错（不报错、只错数）。**
这不是洁癖问题：只把分数阈值从 0.3 换成 0.001（同一个 ckpt、同一个 NMS），mAP@[.5:.75] 就从 **0.5125 变 0.5309**（rank400，`mix_full12e_ep12` vs `..._lo`），框数 12.0→32.0/图。

---

## 1. 四处结构性不一致（会改结论）

### 1.1 「v3 test」有两个 GT 文件，image_id 命名空间不同 → 静默错配 14.5% 的图

| 文件 | 图数 | id 范围 | category_id | info.version |
|---|---|---|---|---|
| `gzda_v3_human_del/annotations/instances_test.json` | 2066 | **1..2399（带空洞）** | **0** | `v0`（元数据没更新） |
| `gzda_v3_human_del/coco/instances_test.json` | 2066 | **1..2066（连续）** | **1** | `v3` |

两者 tile 集合完全相同（2066）、标注逐项相同，但 **image_id 只有 1767 个（85.5%）指向同一张图**。
COCO results 是按 `image_id` 索引的 → 用错文件时，**299/2066（14.5%）的预测被记到别的图上，不会报任何错**。
category_id 0 vs 1 则相反：会硬崩（GT 类目里没有 0，`COCOeval` 直接忽略全部预测 → mAP=0）。

**隔离实测**（`audit/id_namespace_ap_cost.py`：同一份预测，只改 image_id 编号，其余完全不变）

| 臂 | AP50 | AP75 | mAP@[.5:.95] |
|---|---|---|---|
| 正确编号（v3 coco，1..2066） | **0.6505** | 0.2520 | **0.3070** |
| 错误编号（v3 annotations，1..2399 带空洞） | 0.5437 | 0.2116 | 0.2571 |
| 差 | **−0.1068** | −0.0404 | **−0.0499** |

→ **改一个编号，AP50 掉 10.7 点、mAP 掉 5.0 点，全程零报错**。
统一口径：**一律 `coco/instances_test.json`（cat=1, info.version=v3，sha1 `225f12104b38`）**，且 join 键优先 `file_name`。

### 1.2 分数阈值口径不一致：框数差 6~10 倍

| 产物 | 框数/图 | 最小分数 | ≥0.3 的框 |
|---|---|---|---|
| Strip-R-CNN（ours）`std_gzda3test/ours_12e_ep12` | 12.1 | 0.3001 | 25041/25041（100%） |
| YOLO26n-OBB（ep60）`std_gzda3test/yolo26n_obb_ep60` | **119.4** | 0.0010 | 29066/246734（11.8%） |
| mmrotate 原生 `detections.jsonl` | 31.1 | 0.0500 | 35420/64224（55%） |
| rank400 yolo 臂 | 110.2 | 0.0010 | 4518/44097（10.2%） |

→ 主表必须显式写 `score_thr` + 预测框数（rule-24 §8 已有要求，但产物里普遍没有落盘），否则 AP 不可比。

### 1.3 旋转框约定不一致：le90 / ±45° / [0,π) 三种，且 w,h 是否排序也不同

| 模型 | θ 区间（实测） | w<h 比例 | 等价 canonical 映射 |
|---|---|---|---|
| Strip-R-CNN / allobb（mmrotate 0.x） | [-1.5708, 1.5708] | **0.0** | 已是 le90 |
| YOLO26-OBB（ultralytics 8.4.40） | [-1.034, 0.888] | **45.6%** | 需 `if w<h: swap; θ+=π/2` |
| RiO-DETR / v2（配置层） | [0, π) | 预测侧不排序 | 需 `w<h` swap + 相位差 π/2 |
| rbox GT（`poly_to_rbox`） | [-π/2, π/2) | 0.0 | 已是 le90 |

**实测影响**（同一 800 张 glzda_v3 tile，两模型 0.3 阈值下的框一对一匹配）：
- 匹配数 6848/9672（召回 70.8%），平均 IoU 0.8175 —— 几何上说的是同一批目标；
- 但**不规范化**时角度差 mod π：中位 5.56°、p90 89.5°、**50.7% 的匹配对 >5°**；
- **规范化到 le90 后**：中位 1.4°、p90 8.15°、>5° 只剩 13.5%；
- **46.3%** 的 YOLO 框需要轴交换。

→ 任何在 NMS 之后操作 `(w,h,θ)` 的模块（角度先验、长宽比、方向 RoI、角度残差、循环平均）
在两套方言下语义不同；**跨模型插入必须先落 canonical（le90, w≥h, rad），写回时再反变换**。

### 1.4 同一条记录内部三个表示不自洽（边界目标 21%）

`dets_to_records(clip_wh=(1024,1024))`（`Strip-R-CNN/configs/allobb/allobb_infer.py:143-165`）**只 clip poly 和 hbb，不 clip rbox**。
后果：`hbb` 是 `bbox(clip(poly))` 而不是 `bbox(poly)`。
- ours：**21.3%** 的框 `hbb ≠ 外接(rbox)`；YOLO 是 0%（它两者都不 clip，但中心可到 −8.8/−12.6 越界）。
- 同一个字段名 `hbb` 在两个模型里语义不同（一个截断、一个原始）。

其他同类问题：`poly` 在 `allobb_pipe_big` 里是 4 点框角、在 `allobb_vl_big` 里叫 `polygon` 且是 7 顶点轮廓、
还多了个 `box_corners`；`image_id` 在 YOLO 的 `predictions.json` 里直接放**文件名字符串**（违反 COCO 语义）。

---

## 2. 两个"分数"层面的坑

### 2.1 GT 的 rbox 与 polygon 本身不自洽，OBB 评测有天花板

`instances_test_rbox.json` 的 21700 个 GT：多边形顶点数中位 **7**（最大 375），**12.7% 是凹多边形**，
minAreaRect 与原始多边形的 IoU：**中位 0.8296、75.7% <0.9、0.91% <0.5**（文件里 `conversion_iou` 自己也记了同样的值）。
→ OBB（rbox GT）与 segm（polygon GT）两条线的 AP **不可直接比较**，OBB 的 AP 上界被 GT 转换损失压着。
跨任务（检测↔分割）讲统一机制时，这一条必须写进口径说明。

### 2.2 排序 / 精度 / 去重

| 项 | ours | YOLO | mmrotate 原生 |
|---|---|---|---|
| 记录顺序 | 非字典序（按图的尺寸分桶排序） | 字典序 | 字典序 |
| 分数小数位 | 4 | 19（float64 全量） | 6 |
| 坐标小数位 | 2 | 19 | 2~5 |

顺序不一致不影响 micro COCOeval，但**任何按行对齐的比对/融合/逐图分析都会错位**；
分数截断到 4 位会制造并列（AP 排序 tie-break 不稳定）。

---

## 2.5 跨模型同口径表（一个尺子量完，本轮新生效）

`eval/cross_model_table.py`（16 个臂 × 4 个 GT × 显式 score_thr，`work_dirs/eval/cross_model_table.md`）：

| arm | GT | 图 | GT框 | 预测框 | thr | AP50 | AP75 | mAP@[.5:.95] |
|---|---|---|---|---|---|---|---|---|
| gzda_v3: Strip-R-CNN 12e | v3 | 2066 | 21700 | 25041 | 0.3 | **0.6505** | 0.2520 | 0.3070 |
| gzda_v3: YOLO26n-OBB ep60 | v3 | 2066 | 21700 | 29066 | 0.3 | 0.5217 | 0.2029 | 0.2446 |
| gzda_v3: YOLO26n-OBB ep60 | v3 | 2066 | 21700 | 246734 | 0.001 | 0.5934 | 0.2258 | 0.2772 |
| gzda_v0: Strip-R-CNN 12e | v0 | 2399 | 27938 | 36762 | 0.3 | **0.5988** | 0.2281 | 0.2807 |
| gzda_v0: YOLO26n-OBB ep60 | v0 | 2399 | 27938 | 41563 | 0.3 | 0.4721 | 0.1904 | 0.2235 |
| gzda_v0: YOLO26n-OBB ep60 | v0 | 2399 | 27938 | 312324 | 0.001 | 0.5341 | 0.2111 | 0.2519 |
| gzda_v0: allobb 36e sub30k_scene | v0 | 2399 | 27938 | 42332 | 0.3 | 0.5266 | 0.1733 | 0.2339 |
| rank400: mix_full12e_ep12 | r400 | 400 | 4665 | 4802 | 0.3 | 0.6596 | 0.3149 | 0.3369 |
| rank400: mix_full12e_ep12_lo | r400 | 400 | 4665 | 4803 | 0.3 | 0.6596 | 0.3149 | 0.3369 |
| rank400: mix_bysrc | r400 | 400 | 4665 | 5175 | 0.3 | 0.6139 | 0.2348 | 0.2865 |
| rank400: gzda_only / _scene | r400 | 400 | 4665 | 4852/4977 | 0.3 | 0.6322 / 0.6329 | 0.2695 / 0.2740 | 0.3096 / 0.3110 |
| rank400: yolo26n_obb / _ep60 | r400 | 400 | 4665 | 4150/4518 | 0.3 | 0.5428 / 0.5609 | 0.2557 / 0.2856 | 0.2763 / 0.2951 |

两条立刻能用的结论：
1. **同一个 ckpt 只换 score_thr（0.3→0.001），YOLO 的 AP50 从 0.5217 变 0.5934（+7.2 点）**，框数 2.9 万→24.7 万（8.5×）。
   这比 rank400 里 mAP@[.5:.75] 的 +1.8 大得多——所以"阈值口径"不是记录问题，是**能直接制造一个假 SOTA** 的问题。
2. **rank400 的 `mix_full12e_ep12` 与 `_lo` 在同一阈值下完全相同（0.6596/0.3149/0.3369）**：
   原先 summary 里的 0.5125 vs 0.5309 差异**完全来自阈值**（0.3 vs 0.001），不是模型差异。

## 3. 已交付的"一个尺子"

`code_obb/eval/obb_ap.py`（CPU、纯 numpy+shapely，无 torch/mmcv 依赖）：
- 单一 GT、单一 split、`--score-thr` 显式、join 键优先 file_name；
- 10 个 IoU 阈值 0.5:0.05:0.95 micro 汇总，另报 AP50/AP75 与 DOTA 口径；
- **与现有实现对齐验证**：ours 在 gzda_v0 test 上
  `mAP@[.5:.95] 0.2807`、`AP50 0.5988`、`mAP@[.5:.75] 0.4426`
  vs 原 `summary.json` 的 `AP50 0.5986 / mAP@[.5:.75] 0.4423`（差 <0.0005）。

`code_obb/obbdata/reader.py` 统一读取 9 种格式（ours jsonl / yolo jsonl / mmrotate jsonl / coco results /
yolo boxes / big-image scene / big-image VL / vectorllm polygons / coco GT），全部落成
`(key, canonical rbox, scores, labels)`。

---

## 5. 跨任务（分割侧）是同一批病

| 文件 | 记录 | 图 | cat | segmentation | score | id 命名空间命中 |
|---|---|---|---|---|---|---|
| `runs/gzda_v0_test_infer/p3_scnet-r101.segm.json` | 55071 | 723 | **0** | RLE dict | min **0.001**（全量落盘） | v0 723 / v3coco **425** / v3ann 723 |
| `runs/gzda_v0_test_infer/p3_htc-r50.segm.json` | 58179 | 733 | **0** | RLE dict | min 0.001 | v0 733 / v3coco **434** / v3ann 733 |
| `data/gzda_v3_eval/p2pformer_segm.json` | 157424 | **2018**（2066 缺 48） | **1** | RLE dict | min 0.00456（全量） | v0 2018 / v3coco 2018 / v3ann 1727 |
| `runs/gzda_v0_test_infer/yolo26n-seg/predictions.json` | 2399 | 2399 | — | 无（boxes x1y1x2y2） | 顶层 `score` **全 0**（真分数在 `boxes[].score`） | 不可用 |

同一批病：**cat 0/1 混用**、**id 命名空间混用**（p3_* 用 v0 编号，p2pformer 用 v3coco 编号）、**全量落盘（0.001）**、
**RLE vs 多边形 vs 自造 boxes schema**、**图数不齐（2018/2066/2399/723）**。
再加一条只有分割侧才有的：**框/框 IoU 与掩膜 IoU 是两套匹配**，且 GT 的 rbox↔poly 本身 IoU 中位仅 0.83（§2.1），
所以"检测 AP"和"分割 AP"永远不该出现在同一列比较。

## 4. 待做（下一步）

1. ~~把各模型跑过同一个 evaluator~~ **已完成**（16 臂表，§2.5）；RiO-DETR / PKINet 目前没有 OBB 预测产物，等有 ckpt 输出再补行；
2. ~~验证 1.1 的实际危害~~ **已完成**：AP50 **−10.68**、mAP **−4.99**，零报错；
3. ~~把 score_thr / 框数 / GT hash 写进产物~~ **已完成**（`obbdata/writer.py` 自动写 `.meta.json`）；历史产物的 summary.json 仍缺 `gt` 字段，建议按新契约重跑；
4. 统一候选池（第 1.4 的 clip 语义）后再做跨模型融合/集成；
5. 分割侧按同一契约重落盘（RLE 统一、cat 映射、id 用 file_name join、显式 score_thr）。

---

## 6. 复现命令

```bash
PY=/home/wzh26/anaconda3/envs/openmmlab/bin/python
$PY audit/schema_audit.py                 # 27 个产物的字段/约定/几何自洽审计
$PY audit/convention_probe.py             # 角度区间 / le90 / GT 转换损失
$PY audit/align_probe.py                  # 多臂一致性 + 跨模型框匹配
$PY audit/id_namespace_ap_cost.py         # id 命名空间错配的 AP 代价（−10.68 AP50）
$PY eval/cross_model_table.py --jobs 5    # 16 臂同口径表
```
