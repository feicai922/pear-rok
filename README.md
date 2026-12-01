# PEAR + RoK：检测器输出端的旋转框精修器

**PEAR**（Post-nms Edge-Aware Refiner，后处理边界证据精修器）+
**RoK**（Refine-or-Keep，可弃权精修策略）。

挂在**任何 OBB 检测器的原生最终 NMS 之后**，不改检测器内部结构；框数/顺序/类别/分数全部不变；
`g=(0,0,0)` 时输出**精确等于输入**（可弃权）。

- 参数：13,148（2 分量）/ 13,165（3 分量可弃权）
- 入口：`module/pear/`（`load_pear` / `load_pear_rok`）、`train/rok.py`（动作空间/软硬目标/分量先验/臂表）
- 文档：**`CODE_MAP.md`（代码地图 + 审查要点）**、`MODULE_AND_MECHANISM.md`（方法与全部实验）、`NAMING.md`

## 结果（DOTA-v1.0，15 类，检测器全部冻结）

| 宿主 | identity | 最优臂 | ΔmAP50 | ΔmAP75 | 备注 |
|---|---|---|---|---|---|
| YOLO26n-OBB 2.65M | 0.5006 / 0.2923 | RoK 全强度 | +0.24 | **+0.71** | 配对 bootstrap 胜率 100% |
| YOLO26s-OBB ≈10M | 0.6720 / 0.4433 | MG(0.02)+λ0.25 | +0.13 | +0.15 | AP75 胜率 100% |
| Oriented R-CNN R50 | 0.6162 / 0.3411 | 评测中 | — | — | 第二族检测器 |

多 seed（26n）：ΔAP75 = +0.71 / +0.76 / +0.57（均值 **+0.68±0.08**）。
稳定性：RoK-MG(0.05) 在 26s 上 **DR 1.2% / HPR 98.5%**、26n 上 **DR 3.3% / HPR 95.3%**，AP 持平。

## 快速开始

```bash
python -c "import sys; sys.path.insert(0,'.'); from module.pear import load_pear_rok; m=load_pear_rok(); print(sum(p.numel() for p in m.parameters()))"   # 13165
python tests/test_gains3.py && python tests/test_pear_rok.py
```

完整复现流程见 `CODE_MAP.md` 第 3 节。

## 目录

| 目录 | 内容 |
|---|---|
| `module/` | 冻结交付包（只读）+ `pear/` 对外别名 |
| `train/` | 精修器训练、样本导出、RoK 策略出口 |
| `hook/` | PostNMSBundle、ENR 适配器、三宿主接入 |
| `obbdata/` | 9 种格式读写、canonical 化、旋转 IoU（含 HBB 预筛加速） |
| `eval/` | 统一 OBB AP（多类）、快速 AP |
| `tools/` | DOTA 切块、各宿主推理/评测、bootstrap、半分割校准 |
| `results/` | 关键评测结果 json（原始大文件在 `work_dirs/`，被 gitignore 排除） |
| `audit/` | JSON 一致性审计（历史） |
