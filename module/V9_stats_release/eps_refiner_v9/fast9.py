"""Fused matched boundary-statistic and combined evidence readouts."""
import torch
import triton
import triton.language as tl
@triton.jit
def _feature(value,slot:tl.constexpr,h,mean,std,weights,N):
    z=tl.maximum(-6.,tl.minimum(6.,(value-tl.load(mean+slot))/tl.load(std+slot)))
    return z*tl.load(weights+h*N+slot)
@triton.jit
def _support(pos,raw,row,b,peak,den,miss):
    idx=(pos+1.)*8.;lo=tl.maximum(0,tl.minimum(16,idx.to(tl.int32)));hi=tl.minimum(16,lo+1)
    f=tl.maximum(0.,tl.minimum(1.,idx-lo))
    a=tl.exp(tl.load(raw+(b*28+row)*18+lo,mask=row<28,other=0.)-peak)/den
    z=tl.exp(tl.load(raw+(b*28+row)*18+hi,mask=row<28,other=0.)-peak)/den
    edge=tl.where((idx>=0)&(idx<=16),a+f*(z-a),0.)
    return tl.log(.18+.82*(17.*edge+miss))
@triton.jit
def _stats(change,slot:tl.constexpr,side,row,h,mean,std,weights,N):
    v=tl.where(row<28,change,0.)
    avg=tl.sum(v,0)/28.
    s0=tl.sum(tl.where(side==0,v,0.),0);s1=tl.sum(tl.where(side==1,v,0.),0)
    s2=tl.sum(tl.where(side==2,v,0.),0);s3=tl.sum(tl.where(side==3,v,0.),0)
    minimum=tl.minimum(tl.minimum(s0,s1),tl.minimum(s2,s3))/7.
    rms=tl.sqrt(tl.sum(v*v,0)/28.+1e-8)
    return _feature(avg,slot,h,mean,std,weights,N)+_feature(minimum,slot+1,h,mean,std,weights,N)+_feature(rms,slot+2,h,mean,std,weights,N)
@triton.jit
def _apply(box,stride0,stride1,ref,raw,mean,std,weights,bias,head,hbias,blend,out,N:tl.constexpr,MODE:tl.constexpr):
    b=tl.program_id(0);row=tl.arange(0,32);col=tl.arange(0,32);h=tl.arange(0,16)
    bx=tl.load(box+b*stride0);by=tl.load(box+b*stride0+stride1)
    bw=tl.load(box+b*stride0+2*stride1);bh=tl.load(box+b*stride0+3*stride1);ba=tl.load(box+b*stride0+4*stride1)
    rx=tl.load(ref+b*5);ry=tl.load(ref+b*5+1);rw=tl.load(ref+b*5+2);rh=tl.load(ref+b*5+3);ra=tl.load(ref+b*5+4)
    co=tl.cos(ra);sn=tl.sin(ra);tx=(rx-bx)*co+(ry-by)*sn;ty=-(rx-bx)*sn+(ry-by)*co
    ang=ra-ba;ca=tl.cos(ang);sa=tl.sin(ang)
    side=row//7;odd=side%2==1;sign=tl.where(side<2,1.,-1.)
    half=.5*tl.where(odd,bh,bw);thalf=.5*tl.where(odd,bw,bh)
    span=tl.minimum(72.,tl.maximum(3.,.52*half+.075*thalf+1.5))
    tangent=.76*((row%7)/3.-1.)*thalf
    t=sign*tl.where(odd,ty,tx)/(ca*span);s=.5*tl.where(odd,rh-bh,rw-bw)/(ca*span)
    anchor=(half/ca-half-tangent*sa/ca)/span
    logits=tl.load(raw+(b*28+row[:,None])*18+col[None,:],mask=(row[:,None]<28)&(col[None,:]<18),other=0.)
    peak=tl.max(tl.where(col[None,:]<18,logits,-float("inf")),1)
    den=tl.sum(tl.where(col[None,:]<18,tl.exp(logits-peak[:,None]),0.),1)
    miss=tl.exp(tl.load(raw+(b*28+row)*18+17,mask=row<28,other=0.)-peak)/den
    full=_support(anchor+t+s,raw,row,b,peak,den,miss)
    bw1=tl.maximum(bw,.01);bh1=tl.maximum(bh,.01)
    hidden=tl.load(bias+h)
    hidden+=_feature(tl.abs(tl.log(bw1)-tl.log(bh1)),0,h,mean,std,weights,N)
    hidden+=_feature(.5*(tl.log(bw1)+tl.log(bh1)),1,h,mean,std,weights,N)
    hidden+=_feature(tl.sqrt(tx*tx/(bw1*bw1)+ty*ty/(bh1*bh1)+1e-12),2,h,mean,std,weights,N)
    hidden+=_feature(.25*(tl.abs((rw-bw)/bw1)+tl.abs((rh-bh)/bh1)),3,h,mean,std,weights,N)
    hidden+=_feature(tl.abs(ang),4,h,mean,std,weights,N)
    hidden+=_feature(tl.sum(tl.where(row<28,1.-miss,0.),0)/28.,5,h,mean,std,weights,N)
    hidden+=_feature(tl.sum(tl.where(row<28,full,0.),0)/28.,6,h,mean,std,weights,N)
    if MODE == 1:
        hidden+=_stats(_support(anchor+s,raw,row,b,peak,den,miss)-full,7,side,row,h,mean,std,weights,N)
        hidden+=_stats(_support(anchor+2*t+s,raw,row,b,peak,den,miss)-full,10,side,row,h,mean,std,weights,N)
        hidden+=_stats(_support(anchor+t,raw,row,b,peak,den,miss)-full,13,side,row,h,mean,std,weights,N)
        hidden+=_stats(_support(anchor+t+2*s,raw,row,b,peak,den,miss)-full,16,side,row,h,mean,std,weights,N)
    distribution=tl.where(col[None,:]<18,tl.exp(logits-peak[:,None])/den[:,None],0.)
    peak_prob=tl.max(tl.where(col[None,:]<17,distribution,0.),1)
    entropy=-tl.sum(tl.where(col[None,:]<18,distribution*(logits-peak[:,None]-tl.log(den)[:,None]),0.),1)/2.8903717578961645
    hit=1.-miss
    for i in tl.static_range(4):
        valid=(row<28)&(side==i)
        pv=tl.sum(tl.where(valid,peak_prob,0.),0)/7.
        ev=tl.sum(tl.where(valid,entropy,0.),0)/7.
        hv=tl.sum(tl.where(valid,hit,0.),0)/7.
        if MODE == 0:
            hidden+=_feature(pv,7+3*i,h,mean,std,weights,N)
            hidden+=_feature(ev,8+3*i,h,mean,std,weights,N)
            hidden+=_feature(hv,9+3*i,h,mean,std,weights,N)
        else:
            hidden+=_feature(pv,19+3*i,h,mean,std,weights,N)
            hidden+=_feature(ev,20+3*i,h,mean,std,weights,N)
            hidden+=_feature(hv,21+3*i,h,mean,std,weights,N)
    hidden=hidden*tl.sigmoid(hidden)
    strength=tl.load(blend)
    gc=strength*(2*tl.sigmoid(tl.sum(tl.load(head+h)*hidden,0)+tl.load(hbias))-1)
    gs=strength*(2*tl.sigmoid(tl.sum(tl.load(head+16+h)*hidden,0)+tl.load(hbias+1))-1)
    tl.store(out+b*5,rx+gc*(rx-bx));tl.store(out+b*5+1,ry+gc*(ry-by))
    tl.store(out+b*5+2,tl.maximum(.01,rw+gs*(rw-bw)));tl.store(out+b*5+3,tl.maximum(.01,rh+gs*(rh-bh)))
    tl.store(out+b*5+4,ra)
def adjust(b,r,raw,net,kind):
    if kind not in ('stats','fusion'):
        raise ValueError(kind)
    key=(net.fc.weight.data_ptr(),net.fc.weight.device,net.fc.weight.dtype)
    if getattr(net,'_padded_key',None)!=key:
        hidden=net.fc.out_features
        if hidden==16:
            net._padded=(net.fc.weight,net.fc.bias,net.out.weight)
        else:
            import torch.nn.functional as F
            net._padded=(F.pad(net.fc.weight,(0,0,0,16-hidden)),F.pad(net.fc.bias,(0,16-hidden)),F.pad(net.out.weight,(0,16-hidden)))
        net._padded_key=key
    w,bias,head=net._padded
    out=torch.empty_like(r)
    with torch.cuda.device(b.device):
        _apply[(len(b),)](b,b.stride(0),b.stride(1),r.contiguous(),raw.contiguous(),net.mean,net.std,
            w,bias,head,net.out.bias,net.blend,out,net.mean.numel(),0 if kind=='stats' else 1,num_warps=4)
    return out
