"""Exploratory paired comparisons for the switcher fits, including raw TimesNet."""
from score15 import predict,s,interval,summarize,SEEDS,KEYS,OUT,np,pd
from cross15 import run_cross
CANDIDATES=['Switch','Clock','TimeGroup','Roles','ReverseRoles','Both','Shuffle']
CONTROLS=['Times9','Balanced','TimeShared']


def compare():
    data=s.cohorts()
    weights=s.grid.paired_weights(data)
    scores={}
    for k in KEYS[1:]:
        d=data[k]
        for arm in CANDIDATES+CONTROLS:
            for i in SEEDS:
                scores[arm,k,i]=s.values(d,d['bands']['all'],predict(arm,i,k,d),weights[k])
    rng=np.random.default_rng(8134)
    freq=rng.multinomial(6,np.full(6,1/6),size=1000)/6
    rows=[]
    for arm in CANDIDATES:
        for ref in [*CONTROLS,'TimeGroup']+(['ReverseRoles','Both','Shuffle'] if arm=='Roles' else []):
            if arm==ref:continue
            def paired(j):
                return np.stack([np.mean([scores[arm,k,i][j]-scores[ref,k,i][j] for k in KEYS[1:]],0)
                                 for i in SEEDS])
            point,draws=paired(0),paired(1)
            for j,name in enumerate(s.COLS):
                delta=point[:,j]
                stats,_=interval(delta,draws[:,j],freq)
                rows.append(dict(arm=arm,control=ref,metric=name,
                                 wins=int((delta>0 if j<2 else delta<0).sum()),**stats))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'extra_paired.csv',index=False)
    print(t[t.metric==s.COLS[0]].round(6).to_string(index=False))


if __name__=='__main__':
    summarize([*CANDIDATES,'TimeShared','Balanced'],CANDIDATES,['Balanced','TimeShared','Shuffle','ReverseRoles'],'extra_')
    run_cross()
    compare()
