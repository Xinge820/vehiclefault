"""Score all development predictions. This script does not load any held-out test outcomes."""
from survey import np, pd, HERE
from sksurv.util import Surv
from sksurv.metrics import integrated_brier_score, cumulative_dynamic_auc, brier_score
from sksurv.nonparametric import CensoringDistributionEstimator, kaplan_meier_estimator
from scipy.integrate import trapezoid
from sklearn.metrics import roc_auc_score
from classical import GRID
import sys

def evaluate(partial=False):
    d=np.load(HERE/'development.npz')
    u,e=d['val_u'],d['val_event']
    tr=Surv.from_arrays(d['train_event'],d['train_u'])
    # No evaluation after 120. Keep anyone known to survive longer in the control pool.
    va=Surv.from_arrays(e&(u<=120),np.minimum(u,121.))
    G=CensoringDistributionEstimator().fit(tr)
    print('G(48,120)',G.predict_proba(np.array([48.,120.])))
    assert not set(d['train_id']) & set(d['val_id'])
    ix=e&(u<=120)
    first=u[ix,None]<u[None,:]
    denom=first.sum()
    print('events',ix.sum(),'pairs',denom)
    rng=np.random.default_rng(420)
    n=len(u)
    w=rng.multinomial(n,np.full(n,1/n),size=1000).astype('float32')
    def weighted_sum(mat):
        return ((w@mat.T.astype('float32'))*w[:,ix]).sum(1,dtype=float)
    den_boot=weighted_sum(first)
    records=[]
    boot={}
    def rank(name,r):
        z=r[ix,None]-r[None,:]
        value=first*((z>0)+.5*(z==0))
        c=value.sum()/denom
        boot[name]=weighted_sum(value)/den_boot
        low,high=np.quantile(boot[name],[.025,.975])
        return dict(model=name,C120=c,C_low=low,C_high=high)
    # Exact same sign as the earlier time-only diagnostic: minus the latest readout age.
    records.append(rank('MinusLast',d['val_timing'][:,2]-100))
    t,km=kaplan_meier_estimator(e,u)
    print('Validation KM event probability 120',1-km[np.searchsorted(t,120,side='right')-1])
    for name in ['KM','TimeCox','CoxPH','RSF','LSTM','TimesNet','Proposed']:
        path=HERE/(name+'.npz')
        if partial and not path.exists():
            continue
        pred=np.load(path)
        assert np.array_equal(pred['id'],d['val_id'])
        S=pred['S']
        assert S.shape==(n,10) and np.all((S>=0)&(S<=1)) and np.all(np.diff(S,axis=1)<=1e-7)
        row=rank(name,1-S[:,-1])
        row['epoch']=int(pred['epoch']) if 'epoch' in pred else None
        # IPCW cumulative/dynamic AUC. Use a direct weighted ROC cross-check.
        auc,_=cumulative_dynamic_auc(tr,va,1-S[:,[3,9]],GRID[[3,9]])
        for i,h in enumerate([48,120]):
            col=h//12-1
            case=e&(u<=h)
            control=u>h
            weights=case/G.predict_proba(np.minimum(u,h))+control/G.predict_proba(np.array([float(h)]))[0]
            manual=roc_auc_score(case,1-S[:,col],sample_weight=weights)
            assert abs(auc[i]-manual)<1e-4
            row['AUC'+str(h)]=auc[i]
        row['IBS12_120']=integrated_brier_score(tr,va,S,GRID)
        _,bs=brier_score(tr,va,S,GRID)
        row['Brier120']=bs[-1]
        row['P120']=np.mean(1-S[:,-1])
        # Restricted mean time, evaluated on the same grid, IPCW for known outcomes through 120.
        rmst=trapezoid(np.column_stack([np.ones(n),S]),np.r_[0,GRID],axis=1)
        err=rmst-np.minimum(u,120.)
        row['RMST_RMSE']=np.sqrt(np.average(err**2,weights=weights))
        row['RMST_MAE']=np.average(abs(err),weights=weights)
        records.append(row)
    tab=pd.DataFrame(records)
    print(tab.round(6).to_string(index=False))
    if not partial:
        tab.to_csv(HERE/'metrics.csv',index=False)
        out=[]
        point=tab.set_index('model').C120
        for name in boot:
            if name=='Proposed': continue
            delta=boot['Proposed']-boot[name]
            a,b=np.quantile(delta,[.025,.975])
            out.append(dict(contrast='Proposed - '+name,delta_C=point.Proposed-point[name],low=a,high=b))
        comp=pd.DataFrame(out)
        print(comp.round(6).to_string(index=False))
        comp.to_csv(HERE/'paired.csv',index=False)

if __name__=='__main__':
    evaluate('--partial' in sys.argv)

