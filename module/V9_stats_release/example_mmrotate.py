"""Single-image ORCNN / Rotated RetinaNet integration in MMRotate 1.x.

Use the project's compatible torch/MMCV/MMRotate environment. The image tensor
must be the unnormalized, unpadded RGB image in the prediction coordinate frame.
The hook modifies a module-global function temporarily: use single-image serial
inference here, or pass explicit per-image NMS records through the low-level API.
"""
import torch

from eps_refiner_v9 import load_refiner
from eps_refiner_v9.mmrotate_v4 import capture_final_nms, apply_to_instances


@torch.inference_mode()
def predict_one(detector, batch, rgb, refiner):
    if len(batch["data_samples"]) != 1:
        raise ValueError("This hook-based example requires exactly one image")
    with capture_final_nms(detector) as calls:
        sample = detector.predict(
            batch["inputs"], batch["data_samples"], rescale=False
        )[0]
    sample.pred_instances = apply_to_instances(
        refiner, rgb, sample.pred_instances, calls
    )
    return sample


# Construct once; reuse across images:
# refiner = load_refiner(encoder_seed=101, device="cuda", fast=True)
# result = predict_one(detector, preprocessed_batch, rgb_01_unpadded, refiner)
