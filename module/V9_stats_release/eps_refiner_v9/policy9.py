"""Control the input evidence while preserving V8's state, allowed actions, and targets."""
import math
import torch
from torch import nn
from .evidence8 import Gains,features,apply_gains
from .refiner import BoxRefiner,profiles,project
from .deploy import voting_coordinates

def statistics(logits):
    prob=logits.softmax(-1)
    hit=1-prob[...,-1]
    entropy=-(prob*prob.clamp_min(1e-12).log()).sum(-1)/math.log(18.)
    peak=prob[...,:17].amax(-1)
    # Retain side identities. Each statistic is averaged over that side's seven traces.
    return torch.stack((peak.mean(2),entropy.mean(2),hit.mean(2)),-1).flatten(1)

def inputs9(original,stats,kind):
    if kind=='stats':return torch.cat((original[:,:7],stats),1)
    if kind=='fusion':return torch.cat((original,stats),1)
    if kind=='reverse':
        contrast=original[:,7:].reshape(-1,4,3)
        return torch.cat((original[:,:7],contrast[:,[1,0,3,2]].flatten(1)),1)
    if kind=='plain':return original
    raise ValueError(kind)

class Policy(Gains):
    def __init__(self,kind):
        n=31 if kind=='fusion' else 19
        super().__init__(n)
        if kind=='fusion':
            self.fc=nn.Linear(n,10);self.out=nn.Linear(10,2)
            nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def _load_from_state_dict(self,*args,**kwargs):
        self.__dict__.pop('_padded_key',None)
        self.__dict__.pop('_padded',None)
        return super()._load_from_state_dict(*args,**kwargs)
    # Normalization and gain range remain identical to V8's implementation.

class Refiner(nn.Module):
    def __init__(self,kind='stats',fast=False):
        super().__init__()
        self.kind=kind;self.fast=fast;self.image_head=BoxRefiner();self.policy=Policy(kind)
    def forward(self,rgb,boxes,scores,classes,keep,limit,nms_threshold):
        vote=voting_coordinates(boxes,scores,classes,keep,limit,nms_threshold)
        if not len(vote):return vote.clone()
        if rgb.ndim!=3 or rgb.shape[0]!=3 or rgb.dtype!=torch.float32 or vote.dtype!=torch.float32 or rgb.device!=vote.device:
            raise ValueError('Expected same-device float32 RGB and boxes')
        if not torch.isfinite(vote).all() or (vote[:,2:4]<=0).any():raise ValueError('Invalid voted box')
        outs=[]
        for b in vote.split(48):
            logits=self.image_head.logits(profiles(rgb,b),b);r=project(logits,b)
            if self.fast and b.is_cuda:
                from .fast9 import adjust
                outs.append(adjust(b,r,logits,self.policy,self.kind))
            else:
                x=inputs9(features(b,r,logits),statistics(logits),self.kind)
                outs.append(apply_gains(b,r,self.policy(x)))
        return torch.cat(outs)
