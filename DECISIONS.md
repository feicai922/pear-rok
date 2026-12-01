# 决策表：谁该插、插什么、插多大（跨模型 × 跨任务）

> 全部数字来自 `hook/calibrate.py` 的预注册协议：候选臂 {identity, vote, λ=0.25/0.5/1.0}，
> 逐 tile 配对 bootstrap 1000 次（80% 无放回子采样），95% CI；✅ = CI 不含 0。
> 复现：`python obb_postnms.py calibrate --dir <臂目录> --iou 0.75`

## 1. 三个宿主家族 × 两个指标（本轮最终结论）

| 宿主（家族 / NMS） | 样本 | 指标 | 选中臂 | ΔAP | 95% CI |
|---|---|---|---|---|---|
| Strip R-CNN（mmrotate 0.3.4，RoI，**有 NMS**） | 400 tile / 5171 框 | AP50 | **identity（不插）** | 0 | — |
| 同上 | 同上 | AP75 | **vote** | **+0.0118** | [+0.0083, +0.0150] ✅ |
| YOLO26n-OBB（ultralytics 8.4.40，end2end，**无 NMS**，池 0.01） | 800 tile | AP50 | **vote** | **+0.0074** | [+0.0060, +0.0088] ✅ |
| 同上 | 同上 | AP75 | **λ=0.25** | **+0.0023** | [+0.0007, +0.0038] ✅ |
| YOLO26n-OBB（等阈值池 0.3） | 800 tile | AP50 | **vote** | **+0.0025** | [+0.0016, +0.0032] ✅ |
| 同上 | 同上 | AP75 | **λ=0.25** | **+0.0035** | [+0.0020, +0.0048] ✅ |
| RiO-DETRv2（DETR 系 hgnetv2_x，**无 NMS**） | 80 tile / 1346 框 | AP50 | **vote** | **+0.0345** | [+0.0261, +0.0406] ✅ |
| 同上 | 同上 | AP75 | **vote** | **+0.0281** | [+0.0191, +0.0401] ✅ |

**被协议一致否决的臂**：λ=1.0（V9 原样）在 mmrotate 上 −1.63/−1.77（显著负），在 YOLO 上 −1.08/−2.03（显著负），
只在 DETR 上 AP50 +1.02 ✅ / AP75 跨零。

## 2. 三条不能写死的结论

1. **臂必须逐宿主逐指标选**：同一宿主 AP50 选 vote、AP75 选 λ=0.25（YOLO）；同一臂在不同宿主上符号相反。
2. **NMS-free 宿主的头号收益是"补一次 NMS"，不是模块**：
   DETR 上 ENR 去重单独 **+21.7 AP50 / +6.3 AP75**；YOLO end2end 上等阈值 **−1.0 AP50**（它的集合预测本就已去重）。
   → 先用 `audit` 判宿主类型，再决定要不要 ENR。
3. **恒等回退点必须存在**：λ=0（anchor=survivor）在真实宿主上与宿主输出**逐位相同**（偏差 0.00）；
   这是"插进去不可能更差"的唯一硬保证，任何宿主接入的第一步都应该先跑它。

## 3. 一条命令接入新宿主

```bash
PY=/home/wzh26/anaconda3/envs/openmmlab/bin/python
# ① 诊断（格式/约定/阈值/id 命名空间/内部自洽）
$PY obb_postnms.py audit     --pred <预测.jsonl> --gt <该模型的 GT.json>
# ② 规范化（任意格式 → canonical → ours_jsonl + coco_results + .meta.json 带 provenance）
$PY obb_postnms.py normalize --pred <预测.jsonl> --gt <GT.json> --out work_dirs/norm
# ③ 重建原生 NMS 记录 + 投票/λ 精修（宿主内部一行不改）
$PY obb_postnms.py apply     --pred <预测.jsonl> --images <tile 目录> --host yolo|detr \
                             --arm identity|vote|lam0.25 --out work_dirs/applied
# ④ 标定（预注册规则 + 配对 bootstrap，给出"插不插/插哪个臂"）
$PY obb_postnms.py calibrate --dir work_dirs/<臂目录> --iou 0.75
# ⑤ 统一打分（一个尺子，显式 score_thr）
$PY eval/obb_ap.py --gt <GT.json> --pred work_dirs/applied/predictions.jsonl --score-thr 0.3
```

## 4. 跨任务口径（同一份 provenance）

| 任务 | 值 | 说明 |
|---|---|---|
| OBB 检测（Strip-R-CNN） | AP50 0.6505 / AP75 0.2520 | v3 test 2066 图 |
| 掩膜分割（P2PFormer） | AP 0.2768 / AP50 0.5841 / AP75 0.2347 | 2018 图（覆盖不齐，必须标注） |
| **上界：GT 框→掩膜** | **AP 0.5826 / AP50 0.9859 / AP75 0.6029** | 完美框检测器在掩膜口径的天花板 |
| 场景分类（scene head） | acc 0.9868 / F1 0.9917 | 已饱和，不能当跨任务证据 |

→ 跨任务共享的是**契约 + 守卫 + 标定协议**；"框级算子"最多只能跨"检测类"任务。
