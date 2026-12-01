# V9 stats：精修模块代码交付版

这是架构图对应的 **V9 stats 冻结版本**。本次把已有实现整理为可导入的 Python 包，补充接口说明与一致性检查；没有改变模型、训练权重、增益范围或几何算法，没有把后续未通过实验的原型合入。包版本 0.9.0 仅表示交付格式。

完整部署参数 **13,148**：边界网络 12,794；V9 控制头 354。它是检测器输出端的图像空间旋转框精修模块，不是可以直接替换 backbone 卷积的 EPSConv，也不是 NMS-free 端到端检测器。

## 代码在哪里

| 文件 | 功能 |
|---|---|
| `eps_refiner_v9/module.py` | `V9Refiner` / `load_refiner` 公共入口、输入输出约定 |
| `eps_refiner_v9/policy9.py` | V9 双支路流程、12 个逐边统计量与控制头 |
| `eps_refiner_v9/refiner.py` | RGB 法向探针、边界 CNN、共享角度和四边截距读出 |
| `eps_refiner_v9/evidence8.py` | 7 个共享描述量、19→16→2 控制网络与增益应用 |
| `eps_refiner_v9/deploy.py` | 原生 NMS 后分组、最多 8 个邻框投票 |
| `eps_refiner_v9/fast9.py` | CUDA/Triton 融合统计和控制计算 |
| `eps_refiner_v9/mmrotate_v4.py` | MMRotate 1.x ORCNN / Rotated RetinaNet 接口 |
| `eps_refiner_v9/weights/` | 原始 stats_101 / stats_103 两套权重，字节不变 |
| `example_mmrotate.py` | 单图接入示例 |
| `verify_release.py` | 与冻结版本对照的发布检查 |
| `SOURCE_PROVENANCE.json` | 原始来源、文件变化和权重哈希 |

`evidence8.py` 和 `fast8.py` 保留历史辅助定义，以便准确对照；当前公共入口固定使用 **stats**。`fast=False` 的参考路径仍沿用原特征实现，CUDA 的 `fast=True` 为已部署的统计精简路径。本次没有为减少源文件数量改变计算。

## 运行环境

优先使用已有兼容 MMRotate 1.x 环境，需要 PyTorch、带旋转 IoU/NMS 扩展的 MMCV、MMEngine/MMDetection/MMRotate。CUDA 融合路径还需要 Triton。实际核验版本记录在 `RELEASE_VERIFICATION.json`，不能用仅有 Python 接口的 mmcv-lite 替代旋转算子。

在解压目录下可以直接导入。若需要安装，使用已有环境执行：

```bash
python -m pip install --no-deps -e .
```

第三方依赖需与已有 CUDA/PyTorch 环境匹配；本包不自动更换这些依赖。来源项目代码与权重按项目自身授权使用，第三方库遵守各自许可。

## 最小调用

```python
import torch
from eps_refiner_v9 import load_refiner

refiner = load_refiner(encoder_seed=101, device="cuda", fast=True)
with torch.inference_mode():
    refined_boxes = refiner(
        rgb,                 # float32 [3,H,W], RGB [0,1], 无归一化/填充
        candidate_boxes,     # float32 [N,5]: cx,cy,w,h,theta（弧度）
        candidate_scores,    # float32 [N]
        candidate_labels,    # int64 [N]
        full_nms_keep,       # int64 [K]，完整原生最终 NMS 保留索引
        max_per_img,         # 最终输出上限；-1 表示全部
        nms_iou_threshold,   # 原生最终 NMS 所用阈值
    )
```

所有输入位于同一设备。RGB 和框必须使用同一个像素坐标系。`full_nms_keep` 不要先按 `max_per_img` 截断，分组需要完整保留集合。输出只有更新后的 OBB 坐标，数量和顺序与最终保留框一致；继续使用原来的分数和类别，精修后没有第二次 NMS。不能只传最终框就期望复现包含邻框投票的结果。

CPU/参考检查用 `device="cpu", fast=False`，并要求安装的 MMCV 支持 CPU 旋转算子。首次 CUDA 融合执行有 JIT 编译开销，计时前应预热。

## 接入 ORCNN / Rotated RetinaNet

```python
from eps_refiner_v9 import load_refiner
from example_mmrotate import predict_one

refiner = load_refiner(101, device="cuda", fast=True)
result = predict_one(detector, preprocessed_batch, rgb_01_unpadded, refiner)
```

`predict_one` 内调用 `rescale=False`，所以 `rgb_01_unpadded` 必须对应检测器输入尺度，而不是未经同步缩放的原图。`preprocessed_batch` 是检测器预处理后的字典。示例为单图串行，NMS 捕获器临时修改模块全局引用，不适合多线程共享；批量/并发服务应在宿主中显式传递每张图的原生 NMS 记录。

## 实际机制与贡献边界

1. 分组投票形成参考框 b。
2. 四边各 7 条法向探针、每条 17 个位置，预测位置与 miss，共 4×7×18 概率。
3. 几何读出在 19 个固定残差角、每边 17 个截距假设下边缘化并解码矩形 r。
4. 同一分布的逐边峰值/熵/命中率，加 7 个描述量，进入 19→16→2 MLP，得到中心和尺寸增益。
5. `c_out=c_b+gc*(c_r-c_b)`；`s_out=max(.01,s_b+gs*(s_r-s_b))`；`theta_out=theta_r`。

冻结权重的 `blend=0.5`，有效增益范围 [0.5,1.5]。中心方向、宽高相对修正比例和角度由前面的几何读出决定。控制器不能完全拒绝更新或单独撤回角度，也没有逐框不降低 IoU 的保证。

V9 新增部分是统计控制头与其证据选择；边界网络和几何读出继承 V4.1。整体候选贡献是“同源边界证据下的几何候选与应用幅度分解”。“统计头”“外置 RGB 精修”或“旋转边界分布”单独都不足以宣称原创。

## 效果与成本的口径

历史 DIOR-R 新取 1024 图上，相对 V4.1 的 AP75 点估计为短 ORCNN +0.302、短 RetinaNet +0.117、12 轮 ORCNN +0.839；当时宿主均只用 1536 图训练，RetinaNet 区间跨零。

较强 ORCNN 的 384 张历史开发图：原检测器 / 纯投票 / V4.1 / V9 AP75 分别为 39.276 / 40.398 / 40.615 / 40.624。完整 V9 相对 baseline 的 +1.348 点不能全部归因于 V9 统计头；V9 相对 V4.1 仅 +0.009 点。V9 相对纯投票 AP50 下降 0.640 点。

A10、768、batch1 的既有精修分支 P50：ORCNN 5.091 ms、RetinaNet 8.484 ms；相对 V4.1 约增加 0.124 / 0.327 ms。该时间含分组/投票/GPU 图像采样/网络/几何/控制，不含宿主、原生 NMS、文件读图及 H2D。参数小不等于完整流水线延迟可以忽略。

完整证据及置信区间在 `evidence/`。本次交付核验不新增 AP、延迟或训练结果。

## 本次交付核验

2026-11-23，在用户服务器的 NVIDIA A800 上运行 `verify_release.py`，使用 PyTorch 2.1.2+cu118、MMCV 2.1.0、MMEngine 0.10.5、MMDetection 3.2.0、MMRotate 1.0.0rc1、Triton 2.1.0。

- 两套权重严格加载，所有 state_dict 项与冻结来源逐项相等。
- 新包参考路径与原实现测试输出逐元素相等。
- CUDA 融合与参考路径在该功能样例上的最大坐标差为 4.7684e-7 像素。
- 空输入、输出上限、输入不被修改、Tensor/RotatedBoxes 两种实例类型、切换权重后的融合缓存刷新均通过。

这是交付与集成一致性检查，不是全数据集数值等价证明，也不是在 A800 上重测历史 A10 延迟。完整核验见 `RELEASE_VERIFICATION.json`。服务器代码副本位于 `/workstation2/zhangy/eps_v9_delivery_20261123`，已有默认基线未改动。
