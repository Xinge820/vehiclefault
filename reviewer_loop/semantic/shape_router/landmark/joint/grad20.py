"""Partition a single joint backward by route without rerunning BGE or dropout."""
import torch


def correction(g,t,l):
    tt=t@t
    lt=l@t
    amount=(-(g-t)@t/tt.clamp_min(1e-20)).clamp(0.,1.)
    v=t-l*(lt.clamp_max(0.)/(l@l).clamp_min(1e-20))
    return v*amount,amount


def cosine(a,b):
    return (a@b)/(a.norm()*b.norm()).clamp_min(1e-20)


def cat(seq):
    return torch.cat([x.reshape(-1) for x in seq])


def name(k):
    if k.startswith('rformer.state_encoder.'):return 'Local'
    if k.startswith('rformer.fusion_layer.'):return 'Dual'
    if k.startswith('rformer.'):return 'Global'
    if k.startswith('fusion_proj.'):return 'Fusion'
    if k.startswith(('shared_backbone.','moe.backbone.')):return 'MLP'
    if k.startswith('moe.lora_'):return 'LoRA'
    if k.startswith('head_hazard.'):return 'Head'
    return 'Semantic'


class Split:
    def __init__(self,net):
        self.blocks={j:[] for j in ['Global','Local','Dual','Fusion','MLP']}
        for k,p in net.named_parameters():
            if p.requires_grad and name(k) in self.blocks:self.blocks[name(k)].append(p)
        assert all(self.blocks.values())
        self.targets=[p for ps in self.blocks.values() for p in ps]
        self.handles=[net.rformer.register_forward_hook(self.record_seq),
                      net.moe.backbone.register_forward_hook(self.record_h)]

    def record_seq(self,m,args,out):
        # Distinct edges prevent double-counting alpha's contribution through seq.
        self.edges=tuple(x.clone() for x in out)
        for y in self.edges:y.retain_grad()
        return self.edges

    def record_h(self,m,args,out):
        self.h=out
        out.retain_grad()

    def part(self,mask):
        # Two VJPs stop before the frozen language model. The incoming gradients
        # already include the complete prediction and auxiliary paths.
        cut=sum(len(self.blocks[j]) for j in ['Global','Local','Dual'])
        a=torch.autograd.grad(self.edges,self.targets[:cut],
            tuple(y*mask[:,None,None] for y in self.incoming),retain_graph=True)
        v=self.in_h.reshape(len(mask),-1,self.h.size(-1))*mask[:,None,None]
        b=torch.autograd.grad(self.h,self.targets[cut:],v.reshape_as(self.h),retain_graph=True)
        out={}
        start=0
        for j,ps in self.blocks.items():
            out[j]=cat((a+b)[start:start+len(ps)])
            start+=len(ps)
        return out

    def apply(self,route,n,change,detail):
        self.incoming=tuple(y.grad.detach().clone() for y in self.edges)
        self.in_h=self.h.grad.detach().clone()
        r=route.flatten()
        mid=(r==1)&(n>=13)&(n<=24)
        long=(r==1)&(n>=25)
        t=self.part(mid)
        l=self.part(long)
        if detail:
            by=[self.part(r==j) for j in range(3)]
        stats=[]
        for key,params in self.blocks.items():
            g=cat([p.grad for p in params])
            u,v=t[key],l[key]
            extra,amount=correction(g,u,v)
            def ratio(x):return x.norm()/g.norm().clamp_min(1e-20)
            fields=[cosine(u,g-u),cosine(u,v),amount,ratio(extra),ratio(u),ratio(v),
                    cosine(g,u),cosine(g+extra,u),cosine(extra,v)]
            if detail:
                a,b,c=[x[key] for x in by]
                fields.extend([cosine(a,b),cosine(a,c),cosine(b,c),cosine(a,u),cosine(c,u),ratio(a+b+c-g)])
            if change:
                for p,d in zip(params,extra.split([p.numel() for p in params])):
                    p.grad.add_(d.view_as(p))
            stats.append(torch.stack(fields))
        names=['cos_rest','cos_long','amount','relative','mid_ratio','long_ratio','before','candidate','guard']
        if detail:names+=['cos01','cos02','cos12','mid0','mid2','partition_error']
        size=torch.stack([mid.sum(),long.sum()]).tolist()
        self.edges=self.h=None
        return [dict(layer=k,mid=size[0],long=size[1],**dict(zip(names,s)))
                for k,s in zip(self.blocks,torch.stack(stats).tolist())]

    def close(self):
        for h in self.handles:h.remove()
