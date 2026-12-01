"""Learn how much of a frozen V4.1 translation and size update to apply, with its angle fixed."""
import torch
from torch import nn
from .refiner import BoxRefiner,profiles,project,layout,axes,quarter_turn
from .deploy import voting_coordinates

def features(box,refined,logits):
    """Paired evidence for removing or doubling either component of the V4.1 update."""
    _,half,span,tangent=layout(box)
    basis=axes(refined[:,4]);basis=torch.stack((basis,quarter_turn(basis),-basis,-quarter_turn(basis)),1)
    translation=((refined[:,:2]-box[:,:2])[:,None]*basis).sum(-1)
    size=(refined[:,[2,3,2,3]]-box[:,[2,3,2,3]])*.5
    theta=(refined[:,4]-box[:,4])[:,None,None]
    prob=logits.softmax(-1);miss=prob[...,17]
    def likelihood(c,s):
        distance=((half+c*translation+s*size)[:,:,None]/theta.cos()-half[:,:,None]-tangent*theta.tan())/span[:,:,None]
        binpos=(distance+1)*8;lo=binpos.floor().long().clamp(0,16);hi=(lo+1).clamp_max(16)
        def take(i):return prob.gather(-1,i[...,None]).squeeze(-1)
        boundary=torch.lerp(take(lo),take(hi),(binpos-lo).clamp(0,1))
        boundary=torch.where((binpos>=0)&(binpos<=16),boundary,0.)
        return (.18+.82*(17*boundary+miss)).log()
    full=likelihood(1.,1.)
    shape=box[:,2:4].clamp_min(.01)
    x=[shape.log().diff(dim=1).abs().flatten(),shape.log().mean(1),
       ((translation[:,:2]/shape).square().sum(1)+1e-12).sqrt(),
       (size[:,:2]/shape).abs().mean(1),theta[:,0,0].abs()]
    x.extend(((1-miss).mean((1,2)),full.mean((1,2))))
    for c,s in ((0.,1.),(2.,1.),(1.,0.),(1.,2.)):
        contrast=likelihood(c,s)-full
        x.extend((contrast.mean((1,2)),contrast.mean(2).amin(1),
                  (contrast.square().mean((1,2))+1e-8).sqrt()))
    return torch.stack(x,1)

def apply_gains(b,r,g):
    center=r[:,:2]+(g[:,:1]-1)*(r[:,:2]-b[:,:2])
    size=(r[:,2:4]+(g[:,1:2]-1)*(r[:,2:4]-b[:,2:4])).clamp_min(.01)
    return torch.cat((center,size,r[:,4:5]),1)

class Gains(nn.Module):
    def __init__(self,n=19):
        super().__init__()
        self.fc=nn.Linear(n,16);self.out=nn.Linear(16,2)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
        self.register_buffer('mean',torch.zeros(n));self.register_buffer('std',torch.ones(n))
        self.register_buffer('blend',torch.ones(()))
    def forward(self,x):
        z=((x[:,:self.mean.numel()]-self.mean)/self.std).clamp(-6,6)
        return 1+self.blend*(2*self.out(torch.nn.functional.silu(self.fc(z))).sigmoid()-1)

class EvidenceRefiner(nn.Module):
    def __init__(self,fast=True):
        super().__init__();self.image_head=BoxRefiner();self.policy=Gains();self.fast=fast
    def forward(self,rgb,boxes,scores,classes,keep,limit,nms_threshold):
        vote=voting_coordinates(boxes,scores,classes,keep,limit,nms_threshold)
        if rgb.ndim!=3 or rgb.shape[0]!=3 or rgb.dtype!=torch.float32 or vote.dtype!=torch.float32 or rgb.device!=vote.device:
            raise ValueError('Expected float32 RGB and boxes on the same device')
        if not torch.isfinite(vote).all() or (vote[:,2:4]<=0).any():raise ValueError('Invalid boxes')
        if not len(vote):return vote
        result=[]
        for b in vote.split(48):
            raw=self.image_head.logits(profiles(rgb,b),b);r=project(raw,b)
            if self.fast and b.is_cuda:
                from .fast8 import adjust
                result.append(adjust(b,r,raw,self.policy))
            else:result.append(apply_gains(b,r,self.policy(features(b,r,raw))))
        return torch.cat(result)
