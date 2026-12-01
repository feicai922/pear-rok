"""Public entry point for the frozen V9 stats rotated-box refinement module.

The complete algorithm is in policy9.py, refiner.py, and deploy.py. This file
only packages that implementation; it introduces no new learned mechanism.
"""
from pathlib import Path
from typing import Optional, Union

import torch

from .policy9 import Refiner


class V9Refiner(Refiner):
    """Detector-independent, image-space rotated-box adapter (13,148 parameters).

    Pipeline:
      native-NMS grouping/voting -> RGB boundary evidence -> rectangle r
      -> 19-dimensional evidence statistics -> center/size gains -> refined OBB.

    Forward arguments (one image):
      rgb: float32 [3,H,W], RGB in [0,1], no mean/std normalization, unpadded,
           in the same pixel coordinate system as the native NMS candidates.
      boxes: float32 [N,5] = (cx,cy,w,h,theta), theta in radians.
      scores: float32 [N]; classes: int64 [N].
      keep: int64 [K], FULL native final hard class-wise rotated NMS keep list.
      limit: output cap; -1 means all survivors. Do not truncate keep yourself.
      nms_threshold: IoU threshold used by that native NMS invocation.

    All tensors must be on the same device. Output is [min(K,limit),5] in
    survivor order (or [K,5] for limit=-1). Scores/classes/count/order are
    preserved by the adapter. There is no second NMS after refinement.

    The released checkpoints use gains in [0.5,1.5]. Center and size corrections
    are scaled relative to the voted reference b; angle is taken directly from
    the geometric readout r. This is not an all-update abstention mechanism.

    fast=True uses the original Triton kernel on CUDA. fast=False uses the
    PyTorch reference path. Both preserve the original state_dict layout.
    """

    def __init__(self, fast: bool = True):
        super().__init__(kind="stats", fast=fast)


def load_refiner(
    encoder_seed: int = 101,
    device: Union[str, torch.device] = "cuda",
    fast: bool = True,
    checkpoint: Optional[Union[str, Path]] = None,
) -> V9Refiner:
    """Load an unchanged released checkpoint with strict key/shape checking.

    The two supplied seeds identify boundary-encoder checkpoints. They are not
    separately optimized host-specific heads. A custom checkpoint must retain
    the V9-stats state_dict structure.
    """
    if checkpoint is None:
        if encoder_seed not in (101, 103):
            raise ValueError("Released V9 stats encoder seeds are 101 and 103")
        checkpoint = Path(__file__).resolve().parent / "weights" / f"v9_stats_{encoder_seed}.pth"
    state = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    model = V9Refiner(fast=fast)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
