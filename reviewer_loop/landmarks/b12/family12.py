"""Post hoc robustness check over 16 effects. Does not replace the four planned tests."""
import numpy as np
import pandas as pd
from context12 import HERE,SEEDS,KEYS,s
from fit12 import ARM
from score12 import collect,MEAN,PRIMARY


def bands(draw,point):
    sd=draw.std(axis=1,ddof=1)
    z=np.abs((draw-point[:,None])/sd[:,None]).max(0)
    critical=np.quantile(z,.95)
    p=(1+(z[None,:]>=np.abs(point/sd)[:,None]).sum(1))/(1+len(z))
    return point-critical*sd,point+critical*sd,p


def run():
    out=HERE/'reports'
    ref=pd.read_csv(out/'paired.csv')
    primary=ref[(ref.cohort=='all')&(ref.schedule==MEAN)&(ref.arm==ARM)&ref.band.isin(PRIMARY)].copy()
    assert len(primary)==16
    _,_,boots=collect(s.cohorts(),['Times9','Coord',ARM],SEEDS)
    draws=[]
    for r in primary.itertuples():
        draws.append([np.mean([boots[k,r.band,ARM,i,r.metric]-boots[k,r.band,r.control,i,r.metric]
                               for k in KEYS[1:]],axis=0) for i in SEEDS])
    raw=np.array(draws)
    point=primary.delta.to_numpy()
    n=len(SEEDS)
    weights=np.random.default_rng(8134).multinomial(n,np.full(n,1/n),size=raw.shape[-1])/n
    fixed=raw.mean(axis=1)
    joint=np.einsum('sid,di->sd',raw,weights)
    for draw,lo,hi in [(fixed,'low','high'),(joint,'joint_low','joint_high')]:
        np.testing.assert_allclose(np.quantile(draw,[.025,.975],axis=1),primary[[lo,hi]].to_numpy().T,atol=1e-11)
    t=primary.metric.to_numpy()==s.COLS[0]
    planned=bands(fixed[t],point[t])
    np.testing.assert_allclose(np.array(planned),primary.loc[t,['sim_low','sim_high','p_family']].to_numpy().T,atol=1.e-11)
    result=primary[['band','control','metric','delta']].copy()
    for name,draw in [('vehicle',fixed),('joint',joint)]:
        result[name+'_lo'],result[name+'_hi'],result[name+'_p']=bands(draw,point)
    result.to_csv(out/'sensitivity16.csv',index=False)
    print(result.round(6).to_string(index=False))


if __name__=='__main__':
    run()
