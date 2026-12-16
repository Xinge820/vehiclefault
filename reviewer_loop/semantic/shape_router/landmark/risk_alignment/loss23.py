"""Training-only pair term on the model's own predicted restricted means."""
import torch
import torch.nn.functional as F


def matched_rank(mu,t,event,route,n):
    # One route per vehicle, same length bands as the prespecified audit.
    band=(n>=13).long()+(n>=25).long()
    group=3*route.reshape(-1)+band
    comparable=(event & (t<=120))[:,None] & (t[:,None]<t[None,:])
    comparable &= group[:,None]==group[None,:]
    count=comparable.sum(1)
    loss=F.softplus((mu[:,None]-mu[None,:])/12.)
    # Give each observed earlier repair one vote irrespective of risk-set size.
    per_event=(loss*comparable).sum(1)/count.clamp_min(1)
    return per_event.sum()/(count>0).sum().clamp_min(1),count
