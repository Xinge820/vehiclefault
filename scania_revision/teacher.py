"""Scania-only teacher statistics. No outcome data or vehicle specifications enter the teacher."""
import torch
from torch import nn
from src.data.preprocess_scania4class import HIST_GROUPS, COUNTER_COLS

def unpack(patches):
    # The first input is log(1+age) >= 0. -99 is the preprocessor's padding sentinel.
    x=patches.transpose(2,3).flatten(1,2)
    return x,x[:,:,0]>=0

def _distance(values,usable,early,late):
    # Each histogram is a separate distribution. A zero-mass row provides no distribution.
    def center(which):
        keep=usable & which
        mean=values.masked_fill(~keep[:,:,None],0).sum(1)/keep.sum(1,keepdim=True).clamp_min(1)
        return mean,keep.any(1)
    head,a=center(early)
    tail,b=center(late)
    drift=.5*(tail-head).abs().sum(-1)
    adjacent=usable[:,1:] & usable[:,:-1]
    change=.5*values.diff(dim=1).abs().sum(-1)
    fluct=change.masked_fill(~adjacent,0).sum(1)/adjacent.sum(1).clamp_min(1)
    return torch.stack((drift,fluct),1),torch.stack((a&b,adjacent.any(1)),1)

@torch.no_grad()
def statistics(x,valid):
    # Compare early vs late thirds, and adjacent readouts. Keep histogram and counter units separate.
    x=x.float().masked_fill(~valid[:,:,None],0)
    n=valid.sum(1,keepdim=True)
    rank=valid.long().cumsum(1)
    width=(n//3).clamp_min(1)
    early=valid & (rank<=width)
    late=valid & (rank>n-width)
    cursor=2
    total=x.new_zeros((len(x),2))
    count=torch.zeros_like(total)
    for group in HIST_GROUPS.values():
        h=x[:,:,cursor:cursor+len(group)]
        cursor+=len(group)
        dist,ok=_distance(h,valid & (h.sum(-1)>0),early,late)
        total+=dist*ok
        count+=ok
    hist=total/count.clamp_min(1)
    # The final 16 channels are rolling counter z scores, then scaled counter increments.
    # Use only the first bank for the teacher. Limit z-score outliers at +/- 3.
    k=len(COUNTER_COLS)
    z=x[:,:,-2*k:-k].clamp(-3,3)
    head=(z*early[:,:,None]).sum(1)/width
    tail=(z*late[:,:,None]).sum(1)/width
    drift=(tail-head).abs().mean(-1)
    adjacent=valid[:,1:] & valid[:,:-1]
    change=z.diff(dim=1).abs().mean(-1)
    fluct=(change*adjacent).sum(1)/adjacent.sum(1).clamp_min(1)
    return torch.cat([hist,torch.stack((drift,fluct),1)],1)

class ScaniaTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('center',torch.zeros(4))
        self.register_buffer('scale',torch.ones(4))

    @torch.no_grad()
    def fit(self,training_patches):
        scores=torch.cat([statistics(*unpack(p)) for p in training_patches.split(512)]).cpu()
        # Robust normalization fitted solely on training histories, with no target frequencies.
        self.center.copy_(scores.median(0).values)
        self.scale.copy_((1.4826*(scores-self.center.cpu()).abs().median(0).values).clamp_min(1e-5))
        return self

    def forward(self,x,valid):
        norm=((statistics(x,valid)-self.center)/self.scale).clamp(-4,4)
        summary=.5*(norm[:,:2]+norm[:,2:])
        magnitude,dominant=summary.max(1)
        teacher=torch.where(magnitude>1.,dominant+1,0)
        return teacher,summary

