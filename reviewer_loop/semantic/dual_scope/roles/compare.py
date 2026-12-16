"""Inspect how often the models disagree and whether error changes reflect mean risk shifts."""
from analyze_roles import HERE,B2,folder,a,np,pd,spearmanr
from itertools import combinations,product
import sys
sys.path.insert(0,str(HERE.parent/'trained'))
from level import match

def compare():
    out=HERE/'reports'
    scores=pd.read_csv(out/'scores.csv')
    arms=list(scores.arm.unique())
    seeds=list(scores.seed.unique())
    with np.load(B2/'data/development.npz') as d:
        u,e=d['val_u'],d['val_event']
        train=a.Surv.from_arrays(d['train_event'],d['train_u'])
        val=a.Surv.from_arrays(e&(u<=120),np.minimum(u,121.))
    idx,pairs=a.matrices(u,e)
    def ibs(s): return a.integrated_brier_score(train,val,s,a.END)
    risk={};rows=[];changes=[]
    for seed in seeds:
        with np.load(folder('Base',seed)/'val.npz') as p:
            base=p['S']
        for arm in arms:
            with np.load(folder(arm,seed)/'val.npz') as p:
                s=p['S']
            risk[arm,seed]=1-s[:,-1]
            if arm!='Base':
                other,shift=match(base,risk[arm,seed].mean())
                np.testing.assert_allclose(a.simple(1-base[:,-1],u,e),a.simple(1-other[:,-1],u,e),atol=1e-12)
                rows.append(dict(arm=arm,seed=seed,mean120=risk[arm,seed].mean(),offset=shift,
                                 actual=ibs(s),base=ibs(base),level_matched_base=ibs(other),
                                 residual=ibs(s)-ibs(other)))
    def check(arm,seed,other,seed2):
        x=risk[arm,seed];y=risk[other,seed2]
        c,d=[a.credit(z,idx,pairs)[pairs] for z in (x,y)]
        diff=c-d
        changes.append(dict(arm=arm,seed=seed,other=other,seed2=seed2,
                    comparison='same_seed' if seed==seed2 else 'different_seeds',
                    rho=spearmanr(x,y).statistic,opposite_rank=(abs(diff)==1).mean(),
                    tie_in_either=((c==.5)|(d==.5)).sum(),gain=np.maximum(0,diff).sum(),
                    loss=np.maximum(0,-diff).sum(),net=diff.sum(),C_delta=diff.mean()))
    for arm in arms:
        for i,j in combinations(seeds,2):
            check(arm,i,arm,j)
    for i,j in product(seeds,seeds):
        check('L',i,'G',j)
    for arm in arms:
        if arm in ('G','L'):continue
        for ref in ('G','L','Base'):
            if arm!=ref:
                for i in seeds:check(arm,i,ref,i)
    by_seed=pd.DataFrame(changes)
    by_seed.to_csv(out/'changes.csv',index=False)
    means=by_seed.groupby(['arm','other','comparison'],sort=False)[['rho','opposite_rank','gain','loss','net','C_delta']].mean()
    means.to_csv(out/'changes_mean.csv')
    print(means.round(6).to_string())
    level=pd.DataFrame(rows)
    level.to_csv(out/'level.csv',index=False)
    print(level.groupby('arm').mean().drop(columns='seed').round(6).to_string())
    detail=pd.read_csv(out/'pairs.csv')
    counts=detail.groupby(['arm','condition'],sort=False)[['pairs','mean_credit','gained_vs_G','contribution']].mean()
    for arm in detail.arm.unique():
        np.testing.assert_allclose(counts.loc[arm,'gained_vs_G'].sum(),means.loc[(arm,'G','same_seed'),'net'])
    counts.to_csv(out/'pairs_mean.csv')
    print(counts.round(6).to_string())

if __name__=='__main__':compare()
