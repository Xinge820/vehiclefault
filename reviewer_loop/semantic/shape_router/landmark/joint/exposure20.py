"""Recover the exact mini-batches. Stratify by fixed pre-training Anchor assignments."""
from base20 import *
import hashlib


def main():
    out=[]
    for i in SEEDS:
        order=hashlib.sha256()
        gen=torch.Generator(device='cuda').manual_seed(i+20000)
        folder=ROOT.parent/'length/cache'/f'run{i}'
        assert (folder/'done').read_text()==digest(ROOT.parent/f'retention/models/Anchor/run{i}/adapter.pt')
        for j,k in enumerate(TRAIN):
            with np.load(folder/(k+'.npz')) as d:
                n,r=d['n'],d['r']
                e=d['event']&(d['u']<=120)
                with np.load(ROOT.parent/'inputs'/('parts_'+k+'.npz')) as q:
                    for key in ('id','age'):np.testing.assert_array_equal(q[key],d[key])
            for step,idx in enumerate(torch.randperm(len(n),device='cuda',generator=gen)[:2048].split(128)):
                idx=idx.cpu().numpy()
                order.update(idx.tobytes())
                m=(r[idx]==1)&(n[idx]>=13)&(n[idx]<=24)
                l=(r[idx]==1)&(n[idx]>=25)
                out.append(dict(seed=i,schedule=k,step=j*16+step,medium=m.sum(),long=l.sum(),
                                repairs_mid=(m&e[idx]).sum(),repairs_long=(l&e[idx]).sum()))
        for arm in ARMS:
            info=json.loads((ROOT/f'runs/{arm}/run{i}/verified.json').read_text())
            assert order.hexdigest()==info['orders']
    t=pd.DataFrame(out)
    t.to_csv(OUT/'exposure.csv',index=False)
    g=pd.read_csv(OUT/'gradient.csv').merge(t,on=['step','schedule','seed'],validate='many_to_one')
    g['observed']=g.repairs_mid>0
    print(t[['medium','long','repairs_mid','repairs_long']].sum(),(t.repairs_mid==0).mean())
    print(g[g.arm=='Plain'].groupby(['layer','observed'])[['mid_ratio','opposed','long_conflict','cos_rest']].mean().round(5))


if __name__=='__main__':main()
