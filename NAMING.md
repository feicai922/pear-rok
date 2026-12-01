# 命名对照表（PEAR / RoK）

对外统一用新名字；代码里的历史文件名保持不变（避免动已训权重与已验证数字）。

| 对外 | 全称 | 代码/权重里的历史名 |
|---|---|---|
| **PEAR**（模块） | Post-nms Edge-Aware Refiner | `eps_refiner_v9`、`v9_stats_101.pth`、`V9Refiner`、`v9_2dim` |
| **PEAR-3**（可弃权形态） | PEAR with abstainable 3-component gains | `train/gains3.py`、`V9Refiner3`、`g3_*`、`yolo_g3.pth` |
| **RoK**（策略） | Refine or Keep | "三分量可弃权增益"、"Refine-or-Keep"、`lam`、`kappa`、分量开关 |

## 入口

```python
from module.pear import load_pear, load_pear_rok, PEARRefiner, PEARRefiner3
from train.rok import apply_rok, rok_arms, scale_gain, set_component_priority, ARMS

m = load_pear(101, device='cuda')                 # PEAR，13,148 参数
m = load_pear_rok(checkpoint='...', device='cuda')  # PEAR-3，13,165 参数（未训练=恒等）
```

## 权重

`module/pear/weights/pear_{101,103}.pth` → 软链到 `module/V9_stats_release/eps_refiner_v9/weights/v9_stats_{101,103}.pth`
（同一份权重，字节不变；`load_pear()` 两个名字都能找到）。

## 对照（一次性翻译）

| 旧表述 | 新表述 |
|---|---|
| V9 / V9 stats / 精修器 | PEAR |
| Refine-or-Keep / 三分量可弃权增益 | RoK |
| 增益 head / policy head（354→371） | RoK 头 |
| λ 收缩 | RoK 的整体收缩系数 λ（λ=0 → 恒等） |
| DR / HPR | 退化率 / 高质量保持率（RoK 的验收指标） |
