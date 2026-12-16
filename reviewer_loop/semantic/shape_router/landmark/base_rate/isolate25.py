"""Swap ONLY the task MLP on fixed B16 inputs. Both sides use CPU float32."""
from base25 import *
from torch.nn.functional import linear,gelu
from collections import defaultdict


def predict(x,w,trunk,head,A,B,offset,r):
    def layer(z,j):return linear(z,trunk[j+'.weight'].float(),trunk[j+'.bias'].float())
    h=layer(gelu(layer(x,'0')),'3')
    pooled=(h*w[:,:,None]).sum(1)
    experts=torch.stack([pooled+8.*((pooled@b0)@a) for b0,a in zip(B.float(),A.float())],1)
    z=linear(torch.cat([pooled[:,None],experts],1),
             head['head_hazard.weight'].float(),head['head_hazard.bias'].float())+offset
    return {'Base':z[:,0].double().numpy(),'Full':z[torch.arange(len(r)),r+1].double().numpy()}


def restore(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def run():
    data=sc.s.cohorts()
    W=sc.s.grid.paired_weights(data)
    store=defaultdict(list)
    rows=[]
    for i in SEEDS:
        cache=ROOT.parent/f'retention/cache/run{i}'
        meta=json.loads((cache/'done.json').read_text())
        orig=checkpoint(i)
        saved=restore(source(i))
        ck=restore(prev.path('Plain',i)/'net.pt')
        assert meta['source']==ck['source']==orig['source']==digest(source(i))
        torch.testing.assert_close(ck['offset'],saved['offset'])
        mlp=orig['trunk']
        updated={j:ck['state']['moe.backbone.net.'+j] for j in mlp}
        for k in KEYS[1:]:
            d=data[k]
            p=cache/(k+'.pt')
            assert digest(p)==meta['files'][k]
            a=restore(p)
            q=restore(ROOT.parent/f'length/cache/run{i}/{k}.pt')
            for j,v in [('ids','id'),('age','age')]:
                for source_data in (a,q):np.testing.assert_array_equal(source_data[j].numpy(),d[v])
            r=q['r'].numpy()
            np.testing.assert_array_equal(r,old('Anchor',i,k,d)[1])
            inputs=a['patches'].float()
            assert inputs.shape[:2]==q['w'].shape
            output={s:predict(inputs,q['w'],state,saved['state'],orig['A'],orig['B'],saved['offset'],q['r'])
                    for s,state in [('Initial',mlp),('Swap',updated)]}
            risk={(s,m):sc.predictions(z[:,None],np.zeros_like(r),d)[0]
                  for s,v in output.items() for m,z in v.items()}
            for name,mask in [('all',r>=0),('medium',(r==1)&(sc.band(d['n'])==1)),('long',(r==1)&(d['n']>=25))]:
                ix,pairs=sc.s.a.matrices(d['u'][mask],d['event'][mask])
                w=W[k][:,mask].copy()
                def total(mat):return ((w@mat.T.astype('f'))*w[:,ix]).sum(1,dtype=float)
                den=total(pairs)
                for mode in ('Base','Full'):
                    x,y=[risk[v,mode][mask] for v in ('Initial','Swap')]
                    base,swap=[sc.s.a.credit(v,ix,pairs) for v in (x,y)]
                    diff=swap-base
                    delta=diff.sum()/pairs.sum()
                    rows.append(dict(seed=i,schedule=k,group=name,mode=mode,
                        initial=base.sum()/pairs.sum(),swap=swap.sum()/pairs.sum(),
                        delta=delta,mean_abs_time=abs(y-x).mean(),mean_time=(x-y).mean()))
                    draws=np.divide(total(diff),den,out=np.full(len(den),np.nan),where=den>0)
                    store[name,mode].append(np.r_[delta,draws])
        print('Swapped',i,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'swap.csv',index=False)
    summary=[]
    for (name,mode),values in store.items():
        v=np.stack(values).reshape(6,3,-1).mean(1)
        samples=v[:,1:].mean(0)
        valid=samples[np.isfinite(samples)]
        low,high=np.quantile(valid,[.025,.975])
        summary.append(dict(group=name,mode=mode,delta=v[:,0].mean(),wins=(v[:,0]>0).sum(),
                            low=low,high=high,draws=len(valid)))
    pd.DataFrame(summary).to_csv(OUT/'swap_paired.csv',index=False)


if __name__=='__main__':run()
