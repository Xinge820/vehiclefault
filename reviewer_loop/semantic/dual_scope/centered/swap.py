"""Test reliance on each stream by breaking its correspondence with the same car."""
from fit import HERE,DATA,b,np,torch,SEEDS
from offset import src,load,logits,survival,pd
from analyze_roles import a
from scania import canonicalize

def donors(d):
    n=d['val_valid'].sum(1)
    age=d['val_age']
    out=np.arange(len(n))[None].repeat(3,axis=0)
    rng=np.random.default_rng(12016)
    for count in np.unique(n):
        ids=np.flatnonzero(n==count)
        ids=ids[np.argsort(age[ids],kind='stable')]
        for group in np.array_split(ids,max(1,round(len(ids)/8))):
            order=rng.permutation(group)
            for j in range(3):
                out[j,order]=np.roll(order,1+j%max(len(order)-1,1))
    assert np.all(n[out]==n[None])
    assert np.all(np.sort(out)==np.arange(len(n)))
    print('unchanged',int((out[0]==np.arange(len(n))).sum()),'age gap median, P95, max',
          np.quantile(abs(age[out]-age),[.5,.95,1.]),flush=True)
    return out

@torch.no_grad()
def run(arms=('Base','Init','Center')):
    d=np.load(DATA)
    x,m=d['val_x'],d['val_valid']
    u,e=d['val_u'],d['val_event']
    mapping=donors(d)
    train=a.Surv.from_arrays(d['train_event'],d['train_u'])
    valid=a.Surv.from_arrays(e&(u<=120),np.minimum(u,121.))
    rows=[]
    net=b.model(202,10)
    for arm in arms:
        for seed in SEEDS:
            root=src(arm,seed)
            ck=torch.load(root/'model.pt',map_location='cpu',weights_only=True)
            load(net,ck)
            stored=[]
            fusion=net.rformer.fusion_layer
            h=fusion.register_forward_pre_hook(lambda module,args:stored.append(args))
            try:z,r,t=logits(net,arm,seed,x,m)
            finally:h.remove()
            seq=[torch.cat([s[k] for s in stored]) for k in range(2)]
            with np.load(root/'val.npz') as prior:
                np.testing.assert_array_equal(prior['router'],r)
                orig=survival(z,ck['offset'])
                np.testing.assert_allclose(prior['S'],orig,rtol=1e-6,atol=1e-6)
            def score(S):
                return a.simple(1-S[:,-1],u,e),a.integrated_brier_score(train,valid,S,a.END)
            c0,i0=score(orig)
            for j,index in enumerate(mapping):
                index=torch.as_tensor(index,device='cuda')
                for k,branch in enumerate(('Global','Local')):
                    start=0
                    def swap(module,args):
                        nonlocal start
                        left=start
                        start+=len(args[0])
                        values=list(args)
                        values[k]=seq[k][index[left:start]]
                        return tuple(values)
                    h=fusion.register_forward_pre_hook(swap)
                    try:q,router,teacher=logits(net,arm,seed,x,m)
                    finally:h.remove()
                    assert start==len(x)
                    np.testing.assert_array_equal(t,teacher)
                    S=survival(q,ck['offset'])
                    c,i=score(S)
                    rows.append(dict(arm=arm,seed=seed,shuffle=j,branch=branch,C120=c,IBS=i,
                        C_drop=c0-c,IBS_increase=i-i0,mean_abs_risk_change=abs(S[:,-1]-orig[:,-1]).mean(),
                        route_change=(router!=r).mean()))
            print('SWAP',arm,seed,flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(HERE/'swap.csv',index=False)
    means=df.groupby(['arm','branch']).mean().drop(columns=['seed','shuffle'])
    means.to_csv(HERE/'swap_means.csv')
    print(means.to_string())
if __name__=='__main__':run()
