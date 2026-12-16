"""Extra paired training. Constrain the actual optimizer step, not its inputs."""
import torch
from grad20 import Split,cat,cosine
from unittest.mock import patch


def project(d,t,l):
    # Projection on two homogeneous halfspaces. Enumerate active sets.
    a=t/t.norm().clamp_min(1e-20)
    b=l/l.norm().clamp_min(1e-20)
    x,y,c=d@a,d@b,a@b
    pa,pb=d-x*a,d-y*b
    v=b-c*a
    both=pa-v*((pa@v)/(v@v).clamp_min(1e-12))
    return torch.where((x>=0)&(y>=0),d,
            torch.where((x<0)&(pa@b>=0),pa,torch.where((y<0)&(pb@a>=0),pb,both)))


class Guard(Split):
    def __init__(self,net):
        super().__init__(net)
        Guard.active=self

    def part(self,mask):
        v=super().part(mask)
        if len(self.store)<2:self.store.append(v)
        return v

    def apply(self,*args):
        self.store=[]
        self.stats=super().apply(*args)
        return self.stats


class Projected(torch.optim.AdamW):
    @torch.no_grad()
    def step(self,closure=None):
        split=Guard.active
        old={k:cat([p.detach() for p in ps]) for k,ps in split.blocks.items()}
        ans=super().step(closure)
        for row in split.stats:
            k=row['layer']
            ps=split.blocks[k]
            d=old[k]-cat([p.detach() for p in ps])
            t,l=[u[k] for u in split.store]
            q=project(d,t,l)
            for p,w in zip(ps,(old[k]-q).split([p.numel() for p in ps])):
                p.copy_(w.view_as(p))
            actual=old[k]-cat([p.detach() for p in ps])
            vals=[cosine(d,t),cosine(actual,t),cosine(d,l),cosine(actual,l),
                  (d-actual).norm()/d.norm().clamp_min(1e-20)]
            row.update(zip(['step_mid','new_mid','step_long','new_long','adjustment'],torch.stack(vals).tolist()))
        return ans


if __name__=='__main__':
    import train20
    with patch.multiple(train20,Split=Guard,ARMS=['Step']),patch.object(torch.optim,'AdamW',Projected):
        train20.run(*train20.prepare())
