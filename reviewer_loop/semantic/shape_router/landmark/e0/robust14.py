"""Monte Carlo sensitivity of the six simultaneous C contrasts. No refits."""
from score14 import OUT,s,KEYS,SEEDS,CANDIDATE,COMPARATORS,simultaneous,raw,predictions,np,pd


def run():
    data=s.cohorts()
    ids=np.unique(np.concatenate([d['id'] for d in data.values()]))
    tasks=[]
    for k in KEYS[1:]:
        d=data[k]
        ranks={}
        for arm in [CANDIDATE,*COMPARATORS]:
            ranks[arm]=[(s.curves(arm,i,k,d) if arm in ('Times9','Coord')
                         else predictions(*raw(arm,i,k,d),d))[0] for i in SEEDS]
        for band in ['all','middle']:
            use=d['bands'][band]
            ix,pairs=s.a.matrices(d['u'][use],d['event'][use])
            credits={a:sum(s.a.credit(z[use],ix,pairs) for z in r) for a,r in ranks.items()}
            diffs=[credits[CANDIDATE]-credits[a] for a in COMPARATORS]
            matrix=np.stack([pairs,*diffs]).reshape(-1,int(use.sum())).T.copy()
            tasks.append((band,np.searchsorted(ids,d['id'][use]),ix,matrix))
    rng=np.random.default_rng(420)
    batches=[]
    for _ in range(20):
        w=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=1000).astype(float)
        draws={'all':[],'middle':[]}
        for band,ix,early,matrix in tasks:
            g=w[:,ix]
            v=((g@matrix).reshape(len(g),4,-1)*g[:,None,early]).sum(-1)
            draws[band].append(v[:,1:]/(len(SEEDS)*v[:,0:1]))
        batches.append(np.hstack([np.mean(draws[t],axis=0) for t in ['all','middle']]))
    ref=pd.read_csv(OUT/'paired.csv').dropna(subset=['sim_low'])
    rows=[]
    for n in (1000,20000):
        tests=[]
        for j,sample in enumerate(np.vstack(batches)[:n].T):
            band=['all','middle'][j//3]
            arm=COMPARATORS[j%3]
            old=ref[(ref.band==band)&(ref.control==arm)].iloc[0]
            lo,hi=np.quantile(sample,[.025,.975])
            if n==1000:
                np.testing.assert_allclose([lo,hi],[old.low,old.high],atol=1e-10)
            row=dict(band=band,control=arm,draws=n,delta=old.delta,low=lo,high=hi)
            tests.append((row,sample))
            rows.append(row)
        simultaneous(tests)
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'precision.csv',index=False)
    print(t.round(7).to_string(index=False))


if __name__=='__main__':run()
