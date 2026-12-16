"""Joint vehicle bootstrap for the primary plan and post-hoc candidates, separately."""
from score15 import OUT,KEYS,SEEDS,np,pd,s,MAIN,BASELINES,predict,simultaneous
from extra15 import CANDIDATES


def main():
    data=s.cohorts()
    ids=np.unique(np.concatenate([d['id'] for d in data.values()]))
    tasks=[]
    contrasts=[(MAIN,b) for b in BASELINES]+[(a,'Times9') for a in CANDIDATES]
    for k in KEYS[1:]:
        d=data[k]
        ix,pairs=s.a.matrices(d['u'],d['event'])
        credits={a:sum(s.a.credit(predict(a,i,k,d)[0],ix,pairs) for i in SEEDS)
                 for a in [MAIN,*BASELINES,*CANDIDATES]}
        matrix=np.stack([pairs,*[credits[a]-credits[b] for a,b in contrasts]])
        tasks.append((np.searchsorted(ids,d['id']),ix,matrix.reshape(-1,len(d['id'])).T.copy()))
    rng=np.random.default_rng(420)
    batches=[]
    for _ in range(20):
        w=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=1000).astype(float)
        draws=[]
        for ix,early,matrix in tasks:
            g=w[:,ix]
            v=((g@matrix).reshape(len(g),len(contrasts)+1,-1)*g[:,None,early]).sum(-1)
            draws.append(v[:,1:]/(len(SEEDS)*v[:,0:1]))
        batches.append(np.mean(draws,axis=0))
    ref=pd.read_csv(OUT/'paired.csv').dropna(subset=['main3_low'])
    extra=pd.read_csv(OUT/'extra_paired.csv')
    rows=[]
    for n in (1000,20000):
        tests=[]
        for (a,b),sample in zip(contrasts,np.vstack(batches)[:n].T):
            if a==MAIN:
                old=ref[ref.control==b].iloc[0]
            else:
                old=extra[(extra.arm==a)&(extra.control==b)&(extra.metric=='C_mean120')].iloc[0]
            lo,hi=np.quantile(sample,[.025,.975])
            if n==1000:np.testing.assert_allclose([lo,hi],[old.low,old.high],atol=1e-10)
            row=dict(arm=a,control=b,draws=n,delta=old.delta,low=lo,high=hi)
            tests.append((row,sample))
            rows.append(row)
        simultaneous(tests[:3],'main3')
        simultaneous(tests[3:],'extra7')
        simultaneous(tests,'all10')
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'precision.csv',index=False)
    print(t[t.draws==20000].round(6).to_string(index=False))


if __name__=='__main__':main()
