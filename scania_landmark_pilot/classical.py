"""Train-only time and classical survival controls for the landmark cohort."""
from survey import HERE, np
from prepare import LENGTH,HORIZON
from sksurv.util import Surv
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib

GRID=np.arange(12,121,12)
def features(x,timing):
    n=timing[:,0].astype(int)
    m=n[:,None]
    mean=x.sum(1)/m
    std=np.sqrt(np.maximum(0,(x.astype(float)**2).sum(1)/m-mean**2))
    last=x[np.arange(len(n)),n-1]
    # Timing-only features use no sensors or labels.
    clock=np.expm1(x[:,:,0].astype(float))
    lag=timing[:,2]
    duration=clock[np.arange(len(n)),n-1]-clock[:,0]
    tx=np.column_stack([np.log1p(n),np.log1p(lag),clock[:,0],duration/(n-1),last[:,1]])
    return tx,np.column_stack([tx,mean,last,std,last-x[:,0]])

def main():
    data=np.load(HERE/'development.npz')
    u,e=data['train_u'],data['train_event']
    y=Surv.from_arrays(e&(u<=HORIZON),np.minimum(u,HORIZON))
    tx,x=features(data['train_x'],data['train_timing'])
    tv,v=features(data['val_x'],data['val_timing'])
    def save(name,p):
        print(name,p.shape,'mean p120',float(1-p[:,-1].mean()))
        np.savez(HERE/(name+'.npz'),id=data['val_id'],S=p)
    t,s=kaplan_meier_estimator(y['event'],y['time'])
    km=np.r_[1.,s][np.searchsorted(t,GRID,side='right')]
    save('KM',np.tile(km,(len(v),1)))
    for name,X,V in [('TimeCox',tx,tv),('CoxPH',x,v),('RSF',x,v)]:
        if name=='RSF':
            model=RandomSurvivalForest(n_estimators=150,min_samples_leaf=50,min_samples_split=150,
                max_features='sqrt',random_state=42,n_jobs=4)
        else:
            from sklearn.feature_selection import VarianceThreshold
            # Ridge-stabilized Cox model. Remove nearly constant summaries.
            model=make_pipeline(VarianceThreshold(1e-8),StandardScaler(),
                CoxPHSurvivalAnalysis(alpha=10. if name=='TimeCox' else 1000.,n_iter=80))
        print('fit',name, X.shape)
        model.fit(X,y)
        if name=='RSF':
            pred=model.predict_survival_function(V)
        else:
            pred=model[-1].predict_survival_function(model[:-1].transform(V))
        p=np.asarray([fn(GRID) for fn in pred])
        assert np.isfinite(p).all()
        save(name,p)
        joblib.dump(model,HERE/(name+'.joblib'),compress=2)
if __name__=='__main__':
    main()

