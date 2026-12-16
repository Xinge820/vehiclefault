from analyze import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis

def inputs(d,g):
    time=d[g+'_timing']
    x=d[g+'_x']
    n=time[:,0].astype(int)
    first=np.expm1(x[:,0,0])
    last=np.expm1(x[np.arange(len(x)),n-1,0])
    age=d[g+'_age']
    np.testing.assert_allclose(age-last,time[:,2],atol=.0001)
    base=np.column_stack([np.log1p(n),first,last,(last-first)/(n-1),x[np.arange(len(x)),n-1,1]])
    return base,np.column_stack([base,age,np.log1p(time[:,2])])
if __name__=='__main__':
    d,age=load('H120')
    x=inputs(d,'train')
    v=inputs(d,'val')
    u,e=d['val_u'],d['val_event']
    w=weights(len(e))
    rows=[]
    for horizon in [120,np.inf]:
        y=Surv.from_arrays(d['train_event']&(d['train_u']<=horizon),np.minimum(d['train_u'],horizon))
        measures=[]
        for name,tr,va in zip(('history_time','history_plus_age_lag'),x,v):
            model=make_pipeline(StandardScaler(),CoxPHSurvivalAnalysis(alpha=10,n_iter=80))
            risk=model.fit(tr,y).predict(va)
            c,s,n=boot([risk],u,e,horizon,w)
            measures.append((c,s))
        a,b=measures
        for label,(c,s) in zip(('history_time','history_plus_age_lag','delta'),[a,b,(b[0]-a[0],b[1]-a[1])]):
            lo,hi=np.quantile(s,[.025,.975])
            rows.append(dict(arm=label,H=horizon,C=c,low=lo,high=hi,pairs=n))
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(ROOT/'clock_baseline.csv',index=False)
