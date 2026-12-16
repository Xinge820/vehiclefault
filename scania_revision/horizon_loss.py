"""Censoring-aware discrete likelihood and dimensionless Eq. 22-25 auxiliaries."""
from typing import NamedTuple
import torch
from torch.nn import functional as F

class LossParts(NamedTuple):
    nll: torch.Tensor
    event_rmse: torch.Tensor
    censored_hinge: torch.Tensor
    capped_time: torch.Tensor

    def objective(self, route=0., regression_weight=.8, censor_weight=.15):
        return self.nll+route+regression_weight*self.event_rmse+censor_weight*self.censored_hinge

def horizon_loss(logits, elapsed, repaired, endpoints, eps=1e-6):
    """endpoints are positive right bin edges. Durations and edges share units.
    Each history starts at its prediction landmark. An early censor contributes only
    completed intervals. The model predicts a capped mean, not a conditional event time.
    """
    if logits.ndim!=2 or not logits.is_floating_point():
        raise ValueError('Expected floating point [vehicle, interval] logits')
    n,k=logits.shape
    if k==0 or n==0 or elapsed.shape!=(n,) or repaired.shape!=(n,) or repaired.dtype!=torch.bool:
        raise ValueError('Need a duration and boolean repair indicator per vehicle')
    z=logits if logits.dtype==torch.float64 else logits.float()
    t=elapsed.to(device=z.device,dtype=z.dtype)
    event=repaired.to(device=z.device)
    grid=torch.as_tensor(endpoints,device=z.device,dtype=z.dtype)
    if grid.shape!=(k,) or not (eps>0):
        raise ValueError('Need one right endpoint per logit and positive epsilon')
    if not (torch.isfinite(grid).all() & (grid>0).all() & (grid[1:]>grid[:-1]).all()
            & torch.isfinite(t).all() & (t>0).all()):
        raise ValueError('Expected finite positive durations and increasing, positive endpoints')
    horizon=grid[-1]
    d=event & (t<=horizon)
    idx=torch.searchsorted(grid,t.contiguous(),right=False)
    hit=d[:,None] & (torch.arange(k,device=z.device)==idx[:,None])
    observed=(t[:,None]>=grid) & ~hit
    nll=(F.softplus(z)*observed+F.softplus(-z)*hit).sum(1).mean()
    S=F.logsigmoid(-z).cumsum(1).exp()
    prev=torch.cat([torch.ones_like(S[:,:1]),S[:,:-1]],1)
    widths=torch.diff(grid,prepend=grid.new_zeros(1))/horizon
    mu=((prev+S)*widths*.5).sum(1)
    error=mu-t.clamp(max=horizon)/horizon
    def rms(x,mask):
        count=mask.sum().to(z.dtype)
        return ((x.square()*mask).sum()/(count+eps)+eps).sqrt()*(count>0)
    return LossParts(nll,rms(error,d),rms(F.relu(-error),~d),mu*horizon)

