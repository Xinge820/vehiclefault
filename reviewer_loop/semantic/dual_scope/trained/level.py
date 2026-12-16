"""Explanatory diagnostic only. Match the mean terminal risk with one common odds multiplier."""
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import brentq
from dual_scores import HERE,DATA,folder,ARMS,a


def match(S,goal):
    # Fit uses predicted risks only, no targets or follow-up.
    z=logit((1-S).clip(1e-12,1-1e-12))
    shift=brentq(lambda v:expit(z[:,-1]+v).mean()-goal,-30,30)
    fitted=1-expit(z+shift)
    assert (np.diff(fitted,axis=1)<=1e-13).all()
    np.testing.assert_allclose((1-fitted[:,-1]).mean(),goal,atol=1e-12)
    return fitted,shift


def run():
    d=np.load(DATA)
    u,e=d['val_u'],d['val_event']
    train=a.Surv.from_arrays(d['train_event'],d['train_u'])
    valid=a.Surv.from_arrays(e&(u<=120),np.minimum(u,121.))
    def ibs(S):
        return a.integrated_brier_score(train,valid,S,a.END)
    rows=[]
    for seed in (42,1,2):
        base=np.load(folder('Base',seed)/'val.npz')
        S=base['S']
        for arm in ARMS[1:]:
            now=np.load(folder(arm,seed)/'val.npz')
            np.testing.assert_array_equal(base['id'],now['id'])
            target=(1-now['S'][:,-1]).mean()
            shifted,delta=match(S,target)
            np.testing.assert_allclose(a.simple(1-shifted[:,-1],u,e),a.simple(1-S[:,-1],u,e),atol=1e-9)
            rows.append(dict(arm=arm,seed=seed,mean120=target,log_odds_offset=delta,
                             original=ibs(S),shifted_base=ibs(shifted),retrained=ibs(now['S']),
                             retrained_minus_shifted=ibs(now['S'])-ibs(shifted)))
    out=pd.DataFrame(rows)
    out.to_csv(HERE/'reports/level.csv',index=False)
    print(out.groupby('arm').mean().drop(columns='seed').to_string())

if __name__=='__main__':run()
