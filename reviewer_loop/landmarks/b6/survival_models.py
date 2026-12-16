"""Single-risk neural survival architectures for landmarked Scania histories."""
import torch
from torch import nn
from torch.nn import functional as F


def summary(x, valid):
    """Prefix-only static summaries. Do not add inspection lag or extra channels."""
    n = valid.sum(1)
    x = x.masked_fill(~valid[:,:,None], 0)
    last = x[torch.arange(len(x),device=x.device), n-1]
    mean = x.sum(1)/n[:,None]
    std = (((x-mean[:,None]).square()*valid[:,:,None]).sum(1)/n[:,None]).sqrt()
    return torch.cat([last,mean,std,last-x[:,0],n[:,None].float().log()],1)


def cox_loss(z, time, event):
    """One complete calendar per update, Breslow convention for tied events."""
    order = torch.argsort(time,descending=True,stable=True)
    t = time[order]
    v = z[order]
    e = event[order]
    ends = torch.searchsorted(-t,-t[e],right=True)-1
    return (torch.logcumsumexp(v,dim=0)[ends]-v[e]).mean()


def breslow(z, time, event, edges):
    order = torch.argsort(time,stable=True)
    t = time[order]
    fail = time[event]
    denom = z[order].double().exp().flip(0).cumsum(0).flip(0)
    jump = 1./denom[torch.searchsorted(t,fail)]
    return ((fail[:,None]<=edges)*jump[:,None]).sum(0)


def pmf_loss(logits, time, observed, edges):
    """Completed intervals only for censoring. Final mass denotes survival past H."""
    event = observed & (time<=edges[-1])
    k = torch.searchsorted(edges,time).clamp_max(len(edges)-1)
    complete = torch.searchsorted(edges,time,right=True)
    lp = logits.log_softmax(1)
    log_surv = torch.logcumsumexp(lp.flip(1),1).flip(1)
    nll = -torch.where(event, lp.gather(1,k[:,None])[:,0],
                       log_surv.gather(1,complete[:,None])[:,0]).mean()
    cif = lp.exp()[:,:-1].cumsum(1)
    # A comparison uses both predictions at i's event bin. No within-bin ties.
    at_i = cif[:,k].T
    pairs = event[:,None] & (edges[k,None] < time[None,:])
    rank = (torch.exp((at_i-at_i.diag()[:,None])/.1)*pairs).mean()
    return nll, rank


def pmf_survival(logits):
    return logits.double().softmax(1)[:,1:].flip(1).cumsum(1).flip(1)


class DeepSurv(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width,128),nn.ReLU(),nn.Dropout(.2),
                                 nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1))

    def forward(self,x):
        return self.net(x).squeeze(1)


class DeepHit(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(width,128),nn.ReLU(),nn.Dropout(.2),
                                    nn.Linear(128,64),nn.ReLU())
        self.cause = nn.Sequential(nn.Linear(width+64,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,11))

    def forward(self,x,m=None):
        return self.cause(torch.cat([x,self.shared(x)],1)), x.new_zeros(())


class DynamicDeepHit(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.gru = nn.GRU(width,64,batch_first=True)
        self.att = nn.Sequential(nn.Linear(width+64,64),nn.Tanh(),nn.Linear(64,1))
        self.next_reading = nn.Linear(64,width)
        self.cause = nn.Sequential(nn.Linear(width+64,128),nn.ReLU(),nn.Dropout(.2),
                                   nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,11))

    def forward(self,x,m):
        n = m.sum(1)
        last = x[torch.arange(len(x),device=x.device), n-1]
        past = m[:,1:]  # states at 0 ... n-2 have an observed next reading
        h,_ = self.gru(x[:,:-1])
        score = self.att(torch.cat([h,last[:,None].expand(-1,h.size(1),-1)],2)).squeeze(-1)
        w = score.masked_fill(~past,-torch.inf).softmax(1)
        context = (w[:,:,None]*h).sum(1)
        error = (self.next_reading(h)-x[:,1:]).square().mean(2)
        aux = ((error*past).sum(1)/past.sum(1)).mean()
        return self.cause(torch.cat([last,context],1)), aux
