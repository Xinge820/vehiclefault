"""Numerical sensitivity of the pre-specified seven C comparisons to resampling count."""
from score26 import *


def run():
    data=s.cohorts()
    ids=np.unique(np.concatenate([d['id'] for d in data.values()]))
    tests=[(a,r) for a in ARMS for r in REF+ARMS[:ARMS.index(a)]]
    tasks=[]
    for k in KEYS[1:]:
        d=data[k]
        ix,pairs=s.a.matrices(d['u'],d['event'])
        with patch.multiple(prev,ARMS=['Center',*ARMS],path=path):
            c={a:sum(s.a.credit(predict(a,i,k,d)[0],ix,pairs) for i in SEEDS) for a in REF+ARMS}
        # Four independent differences span the seven contrasts.
        mat=np.stack([pairs,*[c[a]-c['Center'] for a in ['Times9','TimesAux',*ARMS]]])
        tasks.append((np.searchsorted(ids,d['id']),ix,mat.reshape(-1,len(d['id'])).T.copy()))
    rng=np.random.default_rng(420)
    samples=[]
    for _ in range(20):
        w=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=1000).astype(float)
        ds=[]
        for ix,early,matrix in tasks:
            g=w[:,ix]
            v=((g@matrix).reshape(len(g),5,-1)*g[:,None,early]).sum(-1)
            ds.append(v[:,1:]/(len(SEEDS)*v[:,0:1]))
        vec=dict(zip(['Times9','TimesAux',*ARMS],np.mean(ds,axis=0).T),Center=0.)
        samples.append(np.stack([vec[a]-vec[r] for a,r in tests],1))
    ref=pd.read_csv(OUT/'paired.csv').dropna(subset=['main7_p']).set_index(['arm','control'])
    rows=[]
    for n in [1000,20000]:
        items=[]
        for key,draw in zip(tests,np.vstack(samples)[:n].T):
            old=ref.loc[key]
            lo,hi=np.quantile(draw,[.025,.975])
            if n==1000:np.testing.assert_allclose([lo,hi],[old.low,old.high],rtol=0,atol=1e-10)
            row=dict(arm=key[0],control=key[1],draws=n,delta=old.delta,low=lo,high=hi)
            items.append((row,draw))
            rows.append(row)
        simultaneous(items,'main7')
    pd.DataFrame(rows).to_csv(OUT/'precision.csv',index=False)


if __name__=='__main__':run()
