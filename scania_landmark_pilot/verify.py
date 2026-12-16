"""Check cohort membership, timestamps, boundary handling and padding sensitivity without fitting models."""
from survey import np,pd,HERE,DATA,split
from prepare import AGE,LENGTH,HORIZON
from neural import targets,score
import torch
from types import SimpleNamespace
from src.modules.bge_m3Encoder_update import HybridBGEEncoder
import joblib

def check():
    a,h=targets(np.array([.2,12.,12.2,40.,120.,120.2,160.]),np.array([1,1,1,0,1,1,0],bool))
    assert np.array_equal(h.sum(axis=1),[1,1,1,0,1,0,0])
    assert h[1,0]==1 and h[2,1]==1 and h[4,9]==1 and abs(a[3,3]-1/3)<1e-9
    t=np.array([1.,1.,2.,150.,250.])
    flags=np.array([True,False,True,True,False])
    assert score(t,flags,-t)==1 and score(t,flags,t)==0 and score(t,flags,0*t)==.5
    y,s=split()
    d=np.load(HERE/'development.npz')
    assert not (set(d['train_id'])|set(d['val_id']))&s.survival_test
    pref=pd.read_csv(DATA/'train_operational_readouts.csv',usecols=['vehicle_id','time_step'])
    pref=pref[pref.vehicle_id.isin(s.train|s.selection_val)&(pref.time_step<=AGE)]
    assert not pref.duplicated().any()
    counts=pref.groupby('vehicle_id').size()
    allowed=set(y.index[y.Y>AGE])&set(counts.index[counts>=4])
    prep=joblib.load(HERE/'preprocessor.joblib')
    assert prep.diff_scaler.n_samples_seen_==counts.loc[d['train_id']].sum()
    print('window and target boundary tests passed, training scaler row count',prep.diff_scaler.n_samples_seen_)
    for group,ids in [('train',s.train),('val',s.selection_val)]:
        index=d[group+'_id']
        assert list(index)==sorted(ids&allowed)
        np.testing.assert_allclose(d[group+'_u'],y.loc[index,'Y']-AGE)
        assert np.array_equal(d[group+'_event'],y.loc[index,'event'])
        x=d[group+'_x']
        n=d[group+'_timing'][:,0].astype(int)
        rows=pref[pref.vehicle_id.isin(index)].sort_values(['vehicle_id','time_step']).groupby('vehicle_id').tail(LENGTH)
        valid=np.arange(LENGTH)[None,:]<n[:,None]
        assert np.all(x[~valid]==0)
        np.testing.assert_allclose(np.expm1(x[:,:,0][valid]),rows.time_step.to_numpy(),atol=.0001)
        assert np.array_equal(np.repeat(index,n),rows.vehicle_id)
        print(group,'all retained timestamps match',len(rows),'max',rows.time_step.max(),'n',len(index))
    # Counterfactual perturbation leaves all real observations fixed. Only the auxiliary teacher sees this.
    src=np.arange(LENGTH)[None,:]+n[:,None]-LENGTH
    right=x[np.arange(len(n))[:,None],src.clip(min=0)]
    def teachers(arr):
        patch=torch.from_numpy(arr).reshape(len(n),-1,4,x.shape[2]).transpose(2,3)
        stats=HybridBGEEncoder._calc_stats_enriched(SimpleNamespace(),patch)
        return np.array([a['teacher_id'] for a in stats])
    padded=right.copy()
    padded[src<0]=-99.
    real=teachers(padded)
    repeated=teachers(right)
    print('val teacher actual counts',np.bincount(real,minlength=3),'repeat-first diagnostic',np.bincount(repeated,minlength=3))
    assert np.array_equal(real[n==LENGTH],repeated[n==LENGTH])
    print('val teacher changes',int((real!=repeated).sum()),'among padded samples',int((n<LENGTH).sum()))
    print('All protocol checks passed.')
if __name__=='__main__':
    check()

