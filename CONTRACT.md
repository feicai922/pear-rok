# OBB 统一数据契约 + NMS 后可插拔接口（v1）

> 目的：让"一个模块 + 一个策略"能插到**任意**检测器（一阶段 / 两阶段 / DETR / NMS-free）和**任意任务头**
> （OBB 检测 / 多边形分割 / 场景分类）上，而**不改宿主内部结构**。
> 实现：`obbdata/{canonical,reader,writer}.py`、`hook/{bundle,v9_insert,v9_knobs}.py`、`eval/obb_ap.py`。

---

## 1. 三层契约

```
┌ 数据层 canonical record ── 唯一的框语义（le90, rad, w≥h, pixel-center）
├ 落盘层 format + provenance ── 每种 json 都必须能自证"我是用哪个 GT、哪个阈值、哪个约定算出来的"
└ 接口层 PostNMSBundle + hook ── 每个宿主只需提供 6 个量，其余全在适配层
```

## 2. 数据层：canonical record

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `key` | str/int | ✓ | 图的唯一键（**优先 file_name**） |
| `key_kind` | enum | ✓ | `file_name` / `image_id` / `scene` / `row`（决定 join 语义） |
| `frame` | (W,H) | ✓ | 框所在像素坐标系尺寸（tile 或整景） |
| `rbox` | (N,5) float64 | ✓ | `cx, cy, w, h, θ`；**θ 弧度、le90（w≥h, θ∈(−π/2,π/2]）、像素中心坐标** |
| `scores` | (N,) | ✓ | 原始分数（不预先截断） |
| `labels` | (N,) int | ○ | 类索引；单类任务可为 0 |
| `poly` | (N,M,2) | ○ | 多边形（分割头用；M 可 >4，检测头退化为框角点） |
| `extra` | dict | ○ | 场景概率、时序、来源等 |

**换算规则（唯一权威实现：`obbdata/canonical.py`）**

| 宿主约定 | 判别 | 换到 canonical |
|---|---|---|
| mmrotate `le90` | ｜θ｜≤π/2 且 w≥h 恒成立 | 原样 |
| opencv `oc` | ｜θ｜≤π/2，θ≤0 | θ+π 后 wrap |
| ultralytics（YOLO-OBB） | ｜θ｜≲π/4 为主，w<h 常见 | `if w<h: swap; θ+=π/2` |
| RiO-DETR / v2 | θ∈[0,π)，w<h 常见 | `if w<h: swap; θ+=π/2` |
| 任意 | — | 全部 wrap 到 (−π/2,π/2] |

> 实测：YOLO 侧 **45.6%** 的框需要轴交换；不规范化时两模型匹配对的角度差 p90 89.5°，规范化后 8.2°。

## 3. 落盘层：格式映射 + 强制 provenance

| canonical | `ours_jsonl` | `coco_results` | `dota_txt` |
|---|---|---|---|
| key | `file_name` | `image_id`（**必须查该 GT 的命名空间**） | 文件名主干 |
| rbox | `predictions[].rbox` | `rbox5`（**外挂字段**，别塞进 `bbox`） | 8 点 + score |
| poly | `predictions[].poly`（clip 后） | `segmentation` | 8 点（`Task1_*.txt`） |
| hbb | `predictions[].hbb` | `bbox` = `[x1,y1,x2,y2]`（**声明是 HBB**） | — |
| score | `predictions[].score` | `score` | 末列（6 位） |
| label | — | `category_id`（**必须过 cat_map，别默认 0**） | 每类一个文件 |

**每份产物必须附 `.meta.json`（`writer.py` 自动写）**：
`format=obbdata/v1`、`rbox_convention`、`angle_unit`、`theta_range`、`w_ge_h`、`coord`、
`n_dets`、`score_thr`、`clip_wh`、`gt`（路径）、`gt_key`（sha1 前 12 位）。
→ 这解决了现在 summary.json 里"没有 GT 路径、没有 score_thr、没有约定"的通病。

**GT 注册表（id 命名空间指纹，必须按 sha1 认，不按文件名认）**

| 名字 | 路径 | 图 | id 范围 | cat | info | sha1(前12) |
|---|---|---|---|---|---|---|
| v0 test | `gzda_v0/coco_label/annotations/instances_test.json` | 2399 | 1..2399 | 0 | v0 | `d368e6aafa06` |
| v3 test（annotations，**继承 v0 编号**） | `gzda_v3_human_del/annotations/instances_test.json` | 2066 | 1..2399（333 空洞） | 0 | v0 | — |
| **v3 test（coco，主表口径）** | `gzda_v3_human_del/coco/instances_test.json` | 2066 | 1..2066 连续 | **1** | v3 | `225f12104b38` |
| rank400 | `vectorllm_v3_obb/output/rank400/ann400.json` | 400 | 1..400 | 0 | — | `eab559218498` |

## 4. 校验门（每次评测/落盘前跑，任一红灯即拒绝）

| 门 | 查什么 | 现状 |
|---|---|---|
| G1 命名空间 | `image_id` 与该 GT 的 id→file_name 表逐项对齐 | **299/2066（14.5%）不一致 → AP50 −10.7 点、全程无报错**（`audit/id_namespace_ap_cost.py`） |
| G2 阈值/框数 | `min(score)` 与声明的 `score_thr` 一致；框数写进表 | YOLO 存全量（119 框/图，min 0.001）；ours 全 ≥0.3（12 框/图） |
| G3 角度约定 | `w<h` 比例 + ｜θ｜ 分布 | 0% / 45.6% / 0~π 三种并存 |
| G4 内部自洽 | `rbox` ↔ `poly` ↔ `hbb` 两两一致 | ours **21.3%** 的 `hbb ≠ 外接(rbox)`（clip 语义不一致） |
| G5 clip 语义 | `clip_wh` 是否声明；clip 后有没有重算 rbox | `dets_to_records` 只 clip poly/hbb，不 clip rbox |
| G6 顺序/重复 | 记录顺序、key 重复、survivors 是否按分降序 | ours 非字典序，yolo 字典序 |
| G7 精度 | 坐标/分数小数位 | 2 位 / 4 位 / 19 位并存 |
| G8 类别 id | `category_id ∈ GT.categories` | cat 0 vs 1，混用直接 AP=0 |

## 5. 接口层：PostNMSBundle + 插入契约

### 5.1 宿主只需提供 6 个量

```
PostNMSBundle(boxes[N,5] canonical, scores[N], labels[N], keep[K], nms_iou, frame=(W,H))
```

| 量 | 语义 | 取不到时的退化 |
|---|---|---|
| `boxes/scores/labels` | **NMS 之前**的候选全集（低分阈值即可） | — |
| `keep` | 最终保留索引，**不按 max_per_img 截断** | **ENR**：外部用同一 `iou` 重跑同类硬 NMS 重建 |
| `nms_iou` | 那次 NMS 的阈值 | 用宿主配置值；NMS-free 宿主取"分组阈值"（建议 0.1） |
| `frame` | 框坐标系尺寸 | 从 GT/图像尺寸推 |

**ENR（外部 NMS 重建）是让"一个模块插所有模型"成立的关键**：不需要 NMS 存在、不需要改宿主，
只要候选池；重建完用 `assert_consistent()` 与宿主最终输出逐项断言（数量/坐标/分数/类别）。

### 5.2 五条插入契约（模块作者必须满足）

1. **纯函数、per-image**：输入输出 `(boxes, scores, labels)`，不改入参、不引入跨图状态；
2. **空框安全**：返回 `(0,5)/(0,)/(0,)`，dtype/device 不变；
3. **顺序保持**：输出顺序 = survivor 顺序（下游 summary/落盘都依赖它）；
4. **不发明框**（若增删框，必须自行遵守 `max_per_img` 并重排）；
5. **声明数值域**：入参/出参的 `rbox_convention`、坐标尺度（letterbox / 原图 / 整景）、是否已 clip。

### 5.3 各宿主插入点（已按代码确认）

| 宿主 | 最终化点 | 候选/keep | 角度约定 | 备注 |
|---|---|---|---|---|
| Strip-R-CNN（mmrotate 0.x） | `rotated_bbox_head.py:435` / `rotated_anchor_head.py:688`（NMS 之后） | 捕获 `multiclass_nms_rotated` 的 keep，或 ENR | le90 | 模块自带的 `mmrotate_v4.py` 是 **1.x** 的（`batched_nms`），0.x 需改写 |
| YOLO26-OBB（8.4.40） | `models/yolo/obb/predict.py:55` 之后（`Results.obb=(N,7)`） | **end2end 无 NMS → 必须 ENR** | (−π/4,3π/4)，w,h 不排序 | rgb 必须是 **unpad** 后、未归一化 |
| RiO-DETR/v2 | `engine/rtv4/postprocessor.py:141` 或 `det_engine.py:281` | topk(300) 作候选池 + ENR | [0,π) | 无 RANSAC |
| PKINet / Co-DETR | mmdet `base_dense_head.py:299` | ENR | le90 / HBB | Co-DETR 纯 HBB |

## 6. 跨任务扩展（同一份 bundle 服务三个头）

| 任务 | 用 canonical 的哪部分 | 备注 |
|---|---|---|
| OBB 检测 | `rbox` + `scores` | 主用法 |
| 多边形分割 | `poly`（M 顶点）+ `rbox`（= minAreaRect 一致性检查） | GT 侧 rbox↔poly 的 IoU 中位仅 0.83，必须显式声明用哪个口径评 |
| 场景/图像分类 | 无框；只借 `frame` 与图 → 与框无关 | 走同一 provenance，不进 bundle |

后处理模块（如 V9）只吃 `rbox`；任何"框级"机制天然对分割/分类**不适用**——
跨任务要共享的是**契约与守卫**（canonical、provenance、ENR、λ 标定、恒等回退），不是同一个算子。

### 6.1 实测：一张表三个任务（`eval/cross_task_table.py`，`work_dirs/eval/cross_task_table.md`）

| 任务 | 臂 | 指标 | 值 | GT | 覆盖 |
|---|---|---|---|---|---|
| OBB 检测 | Strip-R-CNN 12e | AP50 / AP75 / mAP | **0.6505** / 0.2520 / 0.3070 | v3 coco | 2066 图 / 25041 框 |
| OBB 检测 | YOLO26n-OBB ep60 | AP50 / AP75 / mAP | **0.5217** / 0.2029 / 0.2446 | v3 coco | 2066 图 / 29066 框 |
| 分割（掩膜） | P2PFormer | AP / AP50 / AP75 | **0.2768** / 0.5841 / 0.2347 | v3 coco | 2018 图 / 157424 框 |
| 分割（掩膜） | **上界：GT 框→掩膜** | AP / AP50 / AP75 | **0.5826** / 0.9859 / 0.6029 | v3 coco | 1695 图 / 21700 框 |
| 场景分类 | Strip-R-CNN scene head | acc / F1 | **0.9868** / 0.9917 | v0 规则（≥3 正 / 0 负） | 1968 tile（1568 正 / 400 负） |

三条必须写进口径的结论：

1. **"完美框检测器"在掩膜口径下只有 AP 0.5826**（把 GT 自己的 rbox 当预测去算 mask AP）。
   也就是说 **框→多边形这一环本身就要吃掉 41.7% 的 mask AP**——检测涨点**不会**线性传递到分割，
   跨任务共享的必须是契约与守卫，不可能是同一个算子。
2. **检测 AP 与分割 AP 是两套匹配**（旋转框 IoU vs 掩膜 IoU），永不同列；且两臂覆盖不同（2066 vs 2018 图），
   表里必须带"覆盖"列。
3. **场景分类已经饱和**（F1 0.9917），它不能当"跨任务验证"的证据；跨任务的真瓶颈在框/掩膜定位。
   GT 侧另有 371 张空图（无标注），任何逐图统计都要显式说明如何处理它们。

## 7. 验收测试（本轮已通过）

| 测试 | 结果 |
|---|---|
| **真实宿主捕获**（Strip R-CNN, mmrotate 0.3.4, CPU） | `assert_consistent` **71/71 tile** 通过；候选 320/tile、keep 14.1/tile |
| **λ=0 在真实宿主上恒等** | AP50/AP75/IoU 三列与宿主输出**完全相同** |
| **NMS-free 宿主**（YOLO26n-OBB, ENR） | 等阈值对照下重建 NMS **−1.04 AP50** → 该类宿主不应重建 |
| ours_jsonl → canonical → ours_jsonl 往返 | 25041/25041 框，最大坐标偏差 **5e-05 px** |
| ours_jsonl → canonical → **COCO results** → reader → 同一 evaluator | AP50 **0.6505** / mAP **0.3070**，与 file_name 直连路径**完全相同**（无损） |
| id 命名空间错配（只改 image_id 编号） | AP50 **−10.68**、mAP **−4.99**，**无任何报错** |
| 跨模型同口径表 | 16 个臂 × 4 个 GT，见 `work_dirs/eval/cross_model_table.md` |
| λ=0 恒等回退 | 偏差 **2.9e-05 px**；真实宿主上与宿主输出逐位相同 |
| **λ 标定协议**（400 tile / 1000 次配对 bootstrap） | AP@0.5 → 不插入；AP@0.75 → 插 vote-only（**+1.18pt，CI [+0.0083,+0.0150]，P=1.000**） |
