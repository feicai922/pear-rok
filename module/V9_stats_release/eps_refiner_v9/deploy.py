"""Lightweight deployable V4.1; one image pass for each published NMS survivor.

Inputs to refine() use the original image coordinate system and the tensors from
native final class-wise hard rotated NMS. Supply untruncated keep plus the final
output limit (or its effective length). Output follows published survivor order.
"""
import torch
from torch import nn
from mmcv.ops import box_iou_rotated
from .refiner import BoxRefiner

def voting_coordinates(boxes,scores,classes,keep,limit,nms_threshold):
    """Sparse class-matched IoU, first native suppressor ownership and at most eight votes."""
    selected=keep if limit<0 else keep[:limit]
    b=boxes[selected]
    if not len(b):
        return b.clone()
    mask=torch.ones_like(scores,dtype=torch.bool)
    mask[keep]=False
    discarded=torch.where(mask)[0]
    if not len(discarded):
        return b.clone()
    # Keep global row IDs to disambiguate overlapping nearby survivors.
    cats,perm=torch.sort(classes[discarded],stable=True)
    discarded=discarded[perm]
    survivors=classes[selected].contiguous()
    starts=torch.searchsorted(cats,survivors)
    lengths=torch.searchsorted(cats,survivors,right=True)-starts
    ii=torch.repeat_interleave(torch.arange(len(b),device=b.device),lengths)
    if not len(ii):
        return b.clone()
    jj=torch.arange(len(ii),device=b.device) + (starts-lengths.cumsum(0)+lengths)[ii]
    assigned=[]; candidates=[]; overlaps=[]
    # Coverage can be computed in bounded chunks even for densely populated images.
    for i,j in zip(ii.split(131072),jj.split(131072)):
        ci=discarded[j]
        ov=box_iou_rotated(b[i].contiguous(),boxes[ci].contiguous(),aligned=True).flatten()
        valid=(ov>nms_threshold)&(scores[selected[i]]>=scores[ci])
        assigned.append(i[valid]);candidates.append(ci[valid]);overlaps.append(ov[valid])
    owner,ci,ov=map(torch.cat,(assigned,candidates,overlaps))
    if not len(owner):
        return b.clone()
    first=torch.full((len(boxes),),len(b),dtype=owner.dtype,device=b.device)
    first.scatter_reduce_(0,ci,owner,reduce='amin',include_self=True)
    use=(owner==first[ci])&(ov>=.5)
    owner,ci,ov=owner[use],ci[use],ov[use]
    if not len(owner):
        return b.clone()
    by_quality=torch.argsort(scores[ci]*ov,descending=True,stable=True)
    order=by_quality[torch.argsort(owner[by_quality],stable=True)]
    owner,ci=owner[order],ci[order]
    ix=torch.arange(len(owner),device=b.device)
    beginnings=torch.ones_like(owner,dtype=torch.bool)
    beginnings[1:]=owner[1:]!=owner[:-1]
    pos=ix-torch.cummax(torch.where(beginnings,ix,0),0).values
    chosen=pos<8
    shape=(len(b),8)
    src=selected[:,None].expand(shape).clone()
    weight=scores.new_zeros(shape)
    src[owner[chosen],pos[chosen]]=ci[chosen]
    weight[owner[chosen],pos[chosen]]=scores[ci[chosen]]
    neighbors=boxes[src]
    da=neighbors[...,4]-b[:,None,4]
    turns=torch.floor(da/(torch.pi/2)+.5)
    angle=da-turns*(torch.pi/2)
    sides=torch.where((turns.long()%2==1)[...,None],neighbors[...,[3,2]],neighbors[...,2:4])
    own=scores[selected]
    norm=(own+weight.sum(1)).clamp_min(1e-8)
    center_size=(own[:,None]*b[:,:4]+(weight[...,None]*torch.cat((neighbors[...,:2],sides),-1)).sum(1))/norm[:,None]
    theta=.5*torch.atan2((weight*(2*angle).sin()).sum(1),own+(weight*(2*angle).cos()).sum(1))
    return torch.cat((center_size,(b[:,4]+theta)[:,None]),1)

class V4Refiner(nn.Module):
    """Contains only the 12,794 deployment parameters. Works with V3 or V4.1 image weights."""
    def __init__(self):
        super().__init__()
        self.image_head=BoxRefiner()
    def forward(self,rgb,boxes,scores,labels,keep,max_per_img,nms_iou):
        vote=voting_coordinates(boxes,scores,labels,keep,max_per_img,nms_iou)
        return self.image_head(rgb,vote,chunk=48)
