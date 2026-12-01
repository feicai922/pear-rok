"""Check packaged V9 against its frozen original, without training or AP tuning."""
import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

import torch
from mmcv.ops import batched_nms
from mmengine.structures import InstanceData
from mmrotate.structures.bbox import RotatedBoxes

from eps_refiner_v9 import load_refiner
from eps_refiner_v9.evidence8 import apply_gains
from eps_refiner_v9.mmrotate_v4 import apply_to_instances


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--original-inference", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("RELEASE_VERIFICATION.json"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    # Legacy code uses top-level imports; the packaged code uses relative imports.
    sys.path.insert(0, str(args.original_inference.resolve()))
    from baseline import load_refiner as original_load

    torch.set_num_threads(1)
    torch.manual_seed(20261123)
    rgb = torch.rand(3, 128, 128, device=args.device)
    boxes = torch.tensor([
        [30., 30., 20., 10., .2], [31., 30., 20., 10., .23],
        [90., 80., 15., 28., -.4], [89., 81., 15., 28., -.37],
        [70., 30., 19., 9., .1], [70., 30., 9., 19., .1 + torch.pi / 2],
        [15., 105., 8., 12., .8],
    ], device=args.device)
    scores = torch.tensor([.95, .8, .9, .7, .85, .6, .5], device=args.device)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 0], device=args.device)
    _, keep = batched_nms(boxes, scores, labels, dict(type="nms_rotated", iou_threshold=.1))
    original_inputs = [x.clone() for x in (rgb, boxes, scores, labels, keep)]
    reports = []
    with torch.inference_mode():
        for seed in (101, 103):
            ref = load_refiner(seed, args.device, fast=False)
            fused = load_refiner(seed, args.device, fast=True)
            old = original_load(seed, args.device, fast=False)
            assert sum(p.numel() for p in ref.parameters()) == 13148
            assert sum(p.numel() for p in ref.policy.parameters()) == 354
            assert set(ref.state_dict()) == set(old.state_dict())
            for key, value in old.state_dict().items():
                torch.testing.assert_close(ref.state_dict()[key], value, rtol=0, atol=0)
            reference_errors, fast_errors = [], []
            for limit in (-1, 2, 0):
                data = (rgb, boxes, scores, labels, keep, limit, .1)
                a, b, c = old(*data), ref(*data), fused(*data)
                torch.testing.assert_close(a, b, rtol=0, atol=0)
                torch.testing.assert_close(b, c, rtol=5e-5, atol=5e-4)
                assert torch.isfinite(c).all() and (c[:, 2:4] > 0).all()
                reference_errors.append(float((a-b).abs().max()) if a.numel() else 0.)
                fast_errors.append(float((b-c).abs().max()) if b.numel() else 0.)
            empty = fused(rgb, boxes[:0], scores[:0], labels[:0], keep[:0], 0, .1)
            assert empty.shape == (0, 5)
            survivors = keep[:2]
            calls = [(boxes, scores, labels, keep, .1)]
            for wrapped in (False, True):
                inst = InstanceData(
                    bboxes=RotatedBoxes(boxes[survivors].clone()) if wrapped else boxes[survivors].clone(),
                    scores=scores[survivors].clone(), labels=labels[survivors].clone(),
                )
                out = apply_to_instances(fused, rgb, inst, calls)
                assert torch.equal(out.scores, inst.scores)
                assert torch.equal(out.labels, inst.labels) and len(out) == len(inst)
                actual = out.bboxes.tensor if wrapped else out.bboxes
                expected = fused(rgb, boxes, scores, labels, keep, 2, .1)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            # A unit gain must preserve the geometric proposal exactly.
            proposal = ref(rgb, boxes, scores, labels, keep, -1, .1)
            unit = apply_gains(boxes[keep], proposal, proposal.new_ones(len(proposal), 2))
            torch.testing.assert_close(unit, proposal, rtol=0, atol=0)
            for old_input, current in zip(original_inputs, (rgb, boxes, scores, labels, keep)):
                assert torch.equal(old_input, current)
            reports.append(dict(seed=seed, parameters=13148, controller_parameters=354,
                                blend=float(ref.policy.blend), state_dict_exact=True,
                                original_reference_max_error=max(reference_errors),
                                fused_reference_max_error=max(fast_errors),
                                empty_pass=True, limits_pass=True, input_unchanged=True,
                                tensor_and_rotatedboxes_adapter_pass=True))
        # Exercise the fused parameter cache, then load the other checkpoint.
        reused = load_refiner(101, args.device, fast=True)
        data = (rgb, boxes, scores, labels, keep, -1, .1)
        reused(*data)
        fresh = load_refiner(103, args.device, fast=True)
        reused.load_state_dict(fresh.state_dict(), strict=True)
        torch.testing.assert_close(reused(*data), fresh(*data), rtol=0, atol=0)
    env = {}
    for name in ("torch", "mmcv", "mmengine", "mmdet", "mmrotate", "triton"):
        try:
            env[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            env[name] = "not reported"
    report = dict(status="passed", algorithm_changed=False, new_AP_experiment=False,
                  device=args.device, gpu=torch.cuda.get_device_name() if str(args.device).startswith("cuda") else None,
                  environment=env, checkpoints=reports, checkpoint_switch_cache_pass=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
