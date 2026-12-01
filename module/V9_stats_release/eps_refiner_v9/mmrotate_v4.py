"""Attach V4.1 to MMRotate 1.x final hard rotated NMS for a single image.

Pass the unpadded float32 RGB image in the same coordinate system as the native
NMS boxes. Use rescale=False if the RGB image is in detector-input coordinates.
"""
from contextlib import contextmanager
from unittest.mock import patch
import torch
from mmrotate.structures.bbox import RotatedBoxes

@contextmanager
def capture_final_nms(model):
    """Use around a single serial model.predict call. Do not share this hook across threads."""
    if hasattr(model,'roi_head'):
        final=model.roi_head.bbox_head._predict_by_feat_single.__func__.__globals__['multiclass_nms']
    else:
        final=model.bbox_head._bbox_post_process.__func__
    scope=final.__globals__
    native=scope['batched_nms']
    calls=[]
    def capture(boxes,scores,labels,nms,*args,**kwargs):
        if nms.get('type')!='nms_rotated' or nms.get('class_agnostic',False):
            raise ValueError('adapter requires class-wise hard rotated NMS')
        output=native(boxes,scores,labels,nms,*args,**kwargs)
        calls.append((boxes,scores,labels,output[1],float(nms['iou_threshold'])))
        return output
    with patch.dict(scope,batched_nms=capture):
        yield calls

@torch.inference_mode()
def apply_to_instances(refiner,rgb,instances,calls):
    out=instances.clone()
    if len(out)==0:
        return out
    if len(calls)!=1:
        raise ValueError('one image and one final NMS invocation required')
    boxes,scores,labels,keep,threshold=calls[0]
    n=len(instances)
    raw=instances.bboxes.tensor if isinstance(instances.bboxes,RotatedBoxes) else instances.bboxes
    torch.testing.assert_close(raw,boxes[keep[:n]])
    torch.testing.assert_close(instances.scores,scores[keep[:n]])
    if not torch.equal(instances.labels,labels[keep[:n]]):
        raise ValueError('survivor classes differ from detector outputs')
    result=refiner(rgb,boxes,scores,labels,keep,n,threshold)
    out.bboxes=RotatedBoxes(result) if isinstance(instances.bboxes,RotatedBoxes) else result
    return out
