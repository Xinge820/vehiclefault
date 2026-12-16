"""Twenty thousand vehicle draws on six-seed mean pair credits for the three primary C gaps."""
from score16 import s,load,predictions,MAIN,PRIMARY,OUT,KEYS,SEEDS,np,pd,simultaneous


def run():
    data=s.cohorts()
    ids=np.unique(np.concatenate([d['id'] for d in data.values()]))
    tasks=[]
    for k in KEYS[1:]:
        d=data[k]
        ix,pairs=s.a.matrices(d['u'],d['event'])
        def pred(a,i):
            if a=='Times9':return s.curves(a,i,k,d)[0]
            return predictions(*load(a,i,k,d),d)[0]
        credit={a:sum(s.a.credit(pred(a,i),ix,pairs) for i in SEEDS) for a in [MAIN,*PRIMARY]}
        mat=np.stack([pairs,*[credit[MAIN]-credit[a] for a in PRIMARY]])
        tasks.append((np.searchsorted(ids,d['id']),ix,mat.reshape(-1,len(d['id'])).T.copy()))
    rng=np.random.default_rng(420)
    batches=[]
    for _ in range(20):
        w=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=1000).astype(float)
        draws=[]
        for ix,early,matrix in tasks:
            g=w[:,ix]
            v=((g@matrix).reshape(len(g),4,-1)*g[:,None,early]).sum(-1)
            draws.append(v[:,1:]/(len(SEEDS)*v[:,0:1]))
        batches.append(np.mean(draws,axis=0))
    ref=pd.read_csv(OUT/'paired.csv').dropna(subset=['main3_p']).set_index('control')
    rows=[]
    for n in (1000,20000):
        tests=[]
        for arm,sample in zip(PRIMARY,np.vstack(batches)[:n].T):
            old=ref.loc[arm]
            lo,hi=np.quantile(sample,[.025,.975])
            if n==1000:np.testing.assert_allclose([lo,hi],[old.low,old.high],atol=1e-10)
            row=dict(control=arm,draws=n,delta=old.delta,low=lo,high=hi)
            tests.append((row,sample))
            rows.append(row)
        simultaneous(tests,'main3')
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'precision.csv',index=False)
    print(t.round(7).to_string(index=False))


if __name__=='__main__':run()
