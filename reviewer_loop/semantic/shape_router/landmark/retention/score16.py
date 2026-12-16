"""B16 vehicle-paired evaluation, on original windows only."""
from retain16 import load
from base16 import *
from final16 import MAIN,ARMS
from score15 import simultaneous
import assess15
from unittest.mock import patch

PRIMARY=['Times9','Balanced','Both']
MODELS=[*PRIMARY,'TimeShared',*ARMS]
COLS=s.COLS


def score():
    data=s.cohorts()
    w=s.grid.paired_weights(data)
    rows,boots=[],{}
    for k,d in data.items():
        for i in SEEDS:
            r=load('Both',i,k,d)[1]
            for arm in MODELS:
                if arm=='Times9':
                    pred=s.curves(arm,i,k,d)
                else:
                    z,actual=load(arm,i,k,d)
                    np.testing.assert_array_equal(actual,r)
                    pred=predictions(z,r,d)
                groups={**d['bands'],**{f'E{j}':r==j for j in range(3)}}
                for band,mask in groups.items():
                    boot=k!='plan' and band in ('all','E1','E2','middle')
                    vals,sample=s.values(d,mask,pred,w[k] if boot else None)
                    rows.append(dict(schedule=k,band=band,arm=arm,seed=i,**dict(zip(COLS,vals))))
                    if boot:boots[k,band,arm,i]=sample
        print(k,flush=True)
    t=pd.DataFrame(rows)
    shifted=t[t.schedule!='plan'].groupby(s.INDEX[1:],as_index=False)[COLS].mean()
    t=pd.concat([t,shifted.assign(schedule='shift_mean')])
    a=t.set_index(s.INDEX)
    for name,arms in [('scores',['Times9','Balanced','TimeShared']),('extra_dispatch',['Both'])]:
        ref=pd.read_csv(B15/f'reports/{name}.csv')
        if name=='extra_dispatch':ref['band']='all'
        ref=ref[ref.arm.isin(arms)].set_index(s.INDEX)
        np.testing.assert_allclose(a.loc[ref.index,COLS],ref[COLS],atol=1e-10,rtol=0)
    t.to_csv(OUT/'scores.csv',index=False)
    t.groupby(s.INDEX[:-1])[COLS].mean().to_csv(OUT/'means.csv')
    rows=[]
    main=[]
    rng=np.random.default_rng(8134)
    for name,seeds in [('all',SEEDS),('first',FIRST),('later',SEEDS[3:])]:
        n=len(seeds)
        freq=rng.multinomial(n,np.full(n,1/n),size=1000)/n
        for key in ['shift_mean',*KEYS[1:]]:
            keys=KEYS[1:] if key=='shift_mean' else [key]
            for band in ['all','middle','E1','E2']:
                for arm in MODELS:
                    if arm==MAIN:continue
                    draw=np.stack([np.mean([boots[k,band,MAIN,i]-boots[k,band,arm,i] for k in keys],axis=0)
                                   for i in seeds])
                    for j,m in enumerate(COLS):
                        d=np.array([a.at[(key,band,MAIN,i),m]-a.at[(key,band,arm,i),m] for i in seeds])
                        result,v=interval(d,draw[:,j],freq)
                        row=dict(cohort=name,schedule=key,band=band,control=arm,metric=m,seeds=n,
                                 wins=(d>0 if j<2 else d<0).sum(),**result)
                        rows.append(row)
                        if name=='all' and key=='shift_mean' and j==0 and arm in PRIMARY:main.append((row,v))
    simultaneous([(r,v) for r,v in main if r['band']=='all'],'main3')
    simultaneous([(r,v) for r,v in main if r['band'] in ('middle','all')],'main6')
    p=pd.DataFrame(rows)
    p.to_csv(OUT/'paired.csv',index=False)
    print(p.dropna(subset=['main3_p']).round(7).to_string(index=False))


if __name__=='__main__':
    with patch.multiple(assess15,OUT=OUT,load_forced=load):
        assess15.summarize(MODELS[1:],MAIN,[a for a in MODELS[1:] if a!=MAIN])
    score()
