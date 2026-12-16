"""Freeze actual routes. Swap only the semantic input or disable the residual."""
from base22 import *
from mod22 import attach,detach
from probe21 import capture,shuffle
from predict22 import Joint


@torch.no_grad()
def changed(model,q,perm):
    net=model.net
    outputs={k:[] for k in ['Original','Off','Shuffle','ModSwap','FlatGate']}
    gates=[]
    for j in range(0,len(q['c']),128):
        s=slice(j,j+128)
        a,c,r,w,m=[q[k][s] for k in ('a','c','r','w','m')]
        probs=torch.nn.functional.one_hot(r,3).float()[:,None,:].expand(-1,8,-1).reshape(-1,3)
        def join(v):return torch.cat((a,v[:,None,:].expand(-1,8,-1)),dim=-1)
        x,swap=join(c),join(q['c'][perm[s]])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            # Direct forward bypasses the additive hook. Keep the trained concatenation.
            base=net.fusion_proj.forward(x)
            raw,g=net.modulation.parts(x)
            gates.append(g.squeeze(-1))
            avg=(g*m[:,:,None]).sum(1,keepdim=True)/m.sum(1)[:,None,None].clamp_min(1)
            changes=dict(Original=net.fusion_proj(x),Off=base,Shuffle=net.fusion_proj(swap),
                         ModSwap=base+net.modulation(swap).to(base.dtype),
                         FlatGate=base+(raw*(avg/g.clamp_min(1e-12))).to(base.dtype))
            for name,residual in changes.items():
                y=(a+residual).masked_fill(~m[:,:,None],0.)
                h=net.moe.forward_routed(y.flatten(0,1),probs).reshape(len(y),8,-1)
                z=net.head_hazard((h*w[:,:,None]).sum(1)).float()+model.offset
                outputs[name].append(z)
    out={k:torch.cat(v) for k,v in outputs.items()}
    torch.testing.assert_close(out['Original'],q['z'],atol=1e-6,rtol=0)
    return {k:v.cpu().numpy() for k,v in out.items()},torch.cat(gates).cpu().numpy()


def run():
    rows,_,_,_,_=b.prepare()
    ctx=cache_for('parts',rows,'cuda')
    stats=[]
    for arm in ARMS:
        model=Joint(arm,SEEDS[0])
        for i in SEEDS:
            if i!=SEEDS[0]:model.load(i)
            folder=ROOT/f'fixed/{arm}/run{i}'
            folder.mkdir(parents=True,exist_ok=True)
            for j,k in enumerate(KEYS[1:]):
                d=rows[k]
                q=capture(model,d,ctx[k])
                r=q['r'].cpu().numpy()
                n=d['dense'][1].sum(1).cpu().numpy()
                valid=q['m'].cpu().numpy()
                with np.load(ROOT/f'runs/{arm}/run{i}/{k}.npz') as v:
                    for key in ['id','age']:np.testing.assert_array_equal(v[key],d[key])
                    np.testing.assert_array_equal(r,v['router'])
                    np.testing.assert_array_equal(q['z'].cpu().numpy(),v['forced'][np.arange(len(r)),r])
                perm=shuffle(r,n,3100+i*4+j)
                pred,gate=changed(model,q,torch.as_tensor(perm,device='cuda'))
                np.savez(folder/(k+'.npz'),id=d['id'],age=d['age'],router=r,**pred)
                multi=valid.sum(1)>1
                span=np.where(valid,gate,-np.inf).max(1)-np.where(valid,gate,np.inf).min(1)
                stats.append(dict(arm=arm,seed=i,schedule=k,n=len(r),multi=multi.sum(),
                    unchanged=(perm==np.arange(len(r))).sum(),mean=gate[valid].mean(),
                    spread=span[multi].mean(),p90=np.quantile(span[multi],.9)))
            print('Replayed',arm,i,flush=True)
            pd.DataFrame(stats).to_csv(OUT/'gates.csv',index=False)
        del model


if __name__=='__main__':run()
