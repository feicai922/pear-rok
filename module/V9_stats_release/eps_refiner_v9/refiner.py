"""Class-agnostic rotation-box refinement from a single RGB image and post-head boxes.
Coordinates are pixel centers, angles in radians, x-axis (cos theta, sin theta).
Each call handles one image. Inputs/output boxes are [cx, cy, w, h, theta].
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

TRACES = 7
BINS = 17
MAX_ANGLE = math.pi / 10

def axes(angle):
    return torch.stack((angle.cos(), angle.sin()), -1)

def quarter_turn(direction):
    return torch.stack((-direction[..., 1], direction[..., 0]), -1)

def layout(boxes):
    u = axes(boxes[:, 4])
    v = quarter_turn(u)
    normal = torch.stack((u, v, -u, -v), 1)
    half = boxes[:, [2, 3, 2, 3]] * .5
    tangent_half = half.roll(1, dims=1)
    span = (.52 * half + .075 * tangent_half + 1.5).clamp(3., 72.)
    steps = torch.linspace(-.76, .76, TRACES, device=boxes.device, dtype=boxes.dtype)
    tangent = tangent_half[..., None] * steps
    return normal, half, span, tangent

def profiles(rgb, boxes):
    """Return N x 4 x 7 x 17 x 4 (RGB and in-image mask). RGB is float [0,1]."""
    normal, half, span, tangent = layout(boxes)
    offsets = torch.linspace(-1, 1, BINS, device=boxes.device, dtype=boxes.dtype)
    along_n = half[...,None] + span[...,None] * offsets
    grid = (boxes[:,None,None,None,:2] + normal[:,:,None,None,:] * along_n[:,:,None,:,None]
            + quarter_turn(normal)[:,:,None,None,:] * tangent[:,:,:,None,None])
    height, width = rgb.shape[-2:]
    size = grid.new_tensor([width,height])
    valid = ((grid >= 0) & (grid <= size-1)).all(-1,keepdim=True)
    grid = (grid + .5) * (2 / size) - 1
    values = F.grid_sample(rgb[None], grid.reshape(1, -1, BINS, 2),
                           align_corners=False, padding_mode='border')
    values = values[0].permute(1,2,0).reshape(len(boxes),4,TRACES,BINS,3)
    return torch.cat((values, valid.to(values)), -1)

def chart(boxes, targets):
    """Match equivalent target parameterizations by the nearest axis, return physical intercepts."""
    normal, half, span, tangent = layout(boxes)
    raw = targets[:,4] - boxes[:,4]
    turns = torch.floor(raw / (math.pi/2) + .5)
    angle = raw - turns * (math.pi/2)
    sides = torch.where((turns.long() % 2 == 1)[:,None], targets[:,[3,2]], targets[:,2:4])
    target_half = sides[:,[0,1,0,1]] * .5
    target_normal = normal * angle.cos()[:,None,None] + quarter_turn(normal) * angle.sin()[:,None,None]
    center_projection = ((targets[:,:2]-boxes[:,:2])[:,None] * target_normal).sum(-1)
    intercept = (target_half + center_projection) / angle.cos()[:,None] - half
    return intercept, angle, target_normal, target_half

def labels(boxes, targets, positive, image_hw):
    normal, half, span, tangent = layout(boxes)
    intercept, angle, target_normal, target_half = chart(boxes,targets)
    d = intercept[:,:,None] - tangent * angle.tan()[:,None,None]
    point = (boxes[:,None,None,:2] + normal[:,:,None] * (half[:,:,None]+d)[...,None]
             + quarter_turn(normal)[:,:,None]*tangent[...,None])
    proj = ((point-targets[:,None,None,:2])*quarter_turn(target_normal)[:,:,None]).sum(-1)
    hit = ((proj.abs() <= target_half.roll(1,1)[:,:,None]) & (d.abs()<=span[:,:,None])
           & positive[:,None,None] & (angle.abs()<=MAX_ANGLE)[:,None,None])
    height,width = image_hw
    hit &= ((point>=0)&(point<=point.new_tensor([width-1,height-1]))).all(-1)
    return d/span[:,:,None], hit, intercept/span, angle

def decode(boxes, intercept, angle):
    """Recover physical rectangle from four signed intercepts (pixels) and shared angle."""
    _, half, _, _ = layout(boxes)
    distances = (half+intercept)*angle.cos()[:,None]
    wh = distances[:,:2]+distances[:,2:]
    u = axes(boxes[:,4]+angle)
    shift = .5*(distances[:,:2]-distances[:,2:])
    center = boxes[:,:2]+shift[:,:1]*u+shift[:,1:]*quarter_turn(u)
    result = torch.cat((center,wh,(boxes[:,4]+angle)[:,None]),1)
    valid = (wh>0).all(1)&torch.isfinite(result).all(1)
    return torch.where(valid[:,None],result,boxes)

def evidence(profiles_, boxes):
    color, mask = profiles_[...,:3], profiles_[...,3:]
    mean = (color*mask).sum((2,3),keepdim=True)/mask.sum((2,3),keepdim=True).clamp_min(1)
    _, half, span, tangent = layout(boxes)
    shape = color.shape[:-1]+(1,)
    relative = torch.linspace(-1,1,BINS,device=color.device,dtype=color.dtype).view(1,1,1,-1,1)
    scale = span.log()[:,:,None,None,None]/4
    ratio = (half.roll(1,1)/half).clamp(.02,50).log()[:,:,None,None,None]/3
    return torch.cat((color, (color-mean)*4, mask, relative.expand(shape),
                      scale.expand(shape),ratio.expand(shape)),-1).flatten(0,1).permute(0,3,1,2).contiguous()

class Encoder(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(10,width,3,padding=1), nn.GroupNorm(4,width), nn.SiLU(),
                                  nn.Conv2d(width,width,3,padding=1), nn.GroupNorm(4,width), nn.SiLU(),
                                  nn.Conv2d(width,width,3,padding=1), nn.GroupNorm(4,width), nn.SiLU())
    def forward(self,p,boxes):
        return self.layers(evidence(p,boxes))

def trace_score(logits, d):
    """d is the predicted signed offset in units of each normal search span [N,4,7,A,I]."""
    prob=logits.softmax(-1)
    curve=.18+.82*(BINS*prob[...,:BINS]+prob[...,BINS:])
    index=(d+1)*((BINS-1)/2)
    left=index.floor().long().clamp(0,BINS-1)
    right=(left+1).clamp_max(BINS-1)
    frac=(index-left).clamp(0,1)
    expanded=curve.unsqueeze(-2).expand(-1,-1,-1,d.shape[-2],-1)
    value=(1-frac)*expanded.gather(-1,left)+frac*expanded.gather(-1,right)
    outside=.18+.82*prob[...,BINS,None,None]
    value=torch.where(index.ge(0)&index.le(BINS-1),value,outside)
    return .5*value.log().sum(2)

def readout(score, boxes, span, intercepts, angles):
    loglik=score-.5*(intercepts/.52).square()
    log_angle=torch.logsumexp(loglik,-1).sum(1)-.5*(angles/.15).square()
    weights=log_angle.softmax(-1)
    angle=(weights*angles).sum(-1)
    offsets=((loglik.softmax(-1)*intercepts).sum(-1)*weights[:,None]).sum(-1)*span
    return decode(boxes,offsets,angle)

def hypotheses(boxes):
    dtype,device=boxes.dtype,boxes.device
    intercepts=torch.linspace(-1,1,BINS,device=device,dtype=dtype)
    angles=torch.linspace(-MAX_ANGLE,MAX_ANGLE,19,device=device,dtype=dtype)[None]
    return intercepts,angles

def project(logits, boxes, mode='joint', fixed_angle=None):
    """Marginalize four independent intercepts conditional on each candidate shared slope."""
    if mode not in ('joint','side','reverse'):
        raise ValueError(mode)
    _,_,span,s=layout(boxes)
    if mode=='reverse':
        logits=logits.flip(2)
    intercepts,angles=hypotheses(boxes)
    if mode=='side':
        angles=angles.new_zeros(1,1)
    if fixed_angle is not None:
        angles=fixed_angle.reshape(-1,1)
    d=intercepts-(s/span[:,:,None])[:,:,:,None,None]*angles.tan()[:,None,None,:,None]
    return readout(trace_score(logits,d),boxes,span,intercepts,angles)

CHART_ANGLES=(0.,-math.pi/30,math.pi/30)

def rotated_chart(boxes, alpha):
    return torch.cat((boxes[:,:4],boxes[:,4:]+alpha),1)

def common_frame(logits_by_chart, boxes, turns=CHART_ANGLES):
    """A single physical rectangle hypothesis evaluated in each virtual candidate chart."""
    if len(logits_by_chart)!=len(turns) or not len(turns):
        raise ValueError('one logit tensor per chart is required')
    _,half,span,s=layout(boxes)
    intercepts,angles=hypotheses(boxes)
    # h+b is the intercept of the rotated support line measured along the reference normal.
    reference=half[:,:,None,None]+span[:,:,None,None]*intercepts
    scores=[]
    for logits,alpha in zip(logits_by_chart,turns):
        tilt=angles-alpha
        ratio=(angles.cos()/tilt.cos())[:,None,:,None]
        physical=reference*ratio-half[:,:,None,None]
        d=(physical[:,:,None]-s[:,:,:,None,None]*tilt.tan()[:,None,None,:,None])/span[:,:,None,None,None]
        scores.append(trace_score(logits,d))
    return readout(torch.stack(scores).mean(0),boxes,span,intercepts,angles)

def mean_rectangles(boxes, predictions):
    all_boxes=torch.stack(predictions)
    delta=all_boxes[:,:,4]-boxes[None,:,4]
    angle=.5*torch.atan2((2*delta).sin().mean(0),(2*delta).cos().mean(0))
    return torch.cat((all_boxes[:,:,:4].mean(0),(boxes[:,4]+angle)[:,None]),1)

class BoxRefiner(nn.Module):
    """Image-space adapter. The same weights can refine boxes from unrelated detectors."""
    def __init__(self):
        super().__init__()
        self.encoder=Encoder()
        self.bin=nn.Conv2d(24,1,1)
        self.miss=nn.Conv2d(24,1,1)
    def logits(self,p,b):
        h=self.encoder(p,b)
        bins=self.bin(h).reshape(-1,4,TRACES,BINS)
        miss=self.miss(h.mean(-1,keepdim=True)).reshape(-1,4,TRACES,1)
        bins=bins.masked_fill(p[...,3]<.5,-20.)
        return torch.cat((bins,miss),-1)
    def forward(self,rgb,boxes,mode='joint',chunk=64):
        if rgb.ndim!=3 or rgb.shape[0]!=3 or boxes.ndim!=2 or boxes.shape[1]!=5:
            raise ValueError('expected RGB [3,H,W] and boxes [N,5]')
        if chunk<1 or boxes.dtype!=torch.float32 or rgb.dtype!=torch.float32 or rgb.device!=boxes.device:
            raise ValueError('expected float32 RGB and boxes on the same device and positive chunk')
        if not torch.isfinite(boxes).all() or (boxes[:,2:4]<=0).any():
            raise ValueError('boxes must be finite with positive dimensions')
        if not len(boxes):
            return boxes.clone()
        out=[]
        for b in boxes.split(chunk):
            p=profiles(rgb,b)
            logits=self.logits(p,b)
            if mode=='multiframe':
                views=[self.logits(profiles(rgb,rotated_chart(b,a)),rotated_chart(b,a)) for a in CHART_ANGLES[1:]]
                out.append(common_frame([logits]+views,b))
            else:
                out.append(project(logits,b,mode))
        return torch.cat(out)

class DirectRefiner(nn.Module):
    """Matched input and convolutional encoder, supervised four offsets plus separate angle."""
    def __init__(self):
        super().__init__()
        self.encoder=Encoder()
        self.read=nn.Sequential(nn.Flatten(), nn.Linear(24*3*4,32),nn.SiLU(),nn.Linear(32,2))
    def predict(self,p,b):
        h=F.adaptive_avg_pool2d(self.encoder(p,b),(3,4))
        raw=self.read(h).reshape(-1,4,2)
        return raw[:,:,0].tanh(), raw[:,:,1].mean(1).tanh()*MAX_ANGLE
    def forward(self,p,b):
        offsets,angle=self.predict(p,b)
        return decode(b,offsets*layout(b)[2],angle)
