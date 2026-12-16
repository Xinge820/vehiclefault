"""Outcome-side diagnostic only. Neither training nor inference imports this module."""
from data13 import HERE,CACHE,KEYS,CSV,COLS,block,pd,np
from reviewer_loop.semantic.shape_router.history import summarize

OUT=HERE/'followup'


def select(t,cut,end):
    """Indices of earliest five and nearest-to-center per grid cell, on 0.2 ticks."""
    t=np.asarray(t)
    if np.any(np.diff(t)<=0) or cut>=end:
        raise ValueError('Expected ordered timestamps and positive follow-up')
    start=t.searchsorted(cut,side='right')
    edges=t.searchsorted(np.minimum(cut+np.arange(1,6)*60,end-1),side='right')
    result=np.full((2,5),-1,int)
    if edges[-1]-start>=5:
        result[0]=start+np.arange(5)
    if (np.diff(np.r_[start,edges])>0).all():
        for j,(a,b) in enumerate(zip(np.r_[start,edges[:-1]],edges)):
            result[1,j]=a+np.abs(t[a:b]-(cut+30+j*60)).argmin()
    return result


def follow(raw,d):
    ids,age=d['id'],d['age']
    ts=raw.time_step.to_numpy()
    ticks=np.rint(ts*5).astype(int)
    np.testing.assert_allclose(ts*5,ticks,atol=1e-7,rtol=0)
    vehicle=raw.vehicle_id.to_numpy()
    cut=np.rint(age*5).astype(int)
    stop=np.rint((age+d['u'])*5).astype(int)
    pos=np.full((len(ids),2,5),-1,int)
    timing=[]
    for i,(a,b) in enumerate(zip(vehicle.searchsorted(ids),vehicle.searchsorted(ids,'right'))):
        t=ticks[a:b]
        past=t[t<=cut[i]]
        assert len(past)>=4
        timing.append([len(past),(cut[i]-past[-1])/5,np.mean(np.diff(past))/5])
        rows=select(t,cut[i],stop[i])
        valid=rows>=0
        obs=t[rows[valid]]
        assert (obs>cut[i]).all() and (obs<=cut[i]+300).all() and (obs<stop[i]).all()
        pos[i][valid]=a+rows[valid]
    with np.load(CACHE/f"score_{d['key']}.npz") as f:
        np.testing.assert_array_equal(f['id'],ids)
        np.testing.assert_array_equal(f['age'],age)
        h=np.c_[f['x'][:,0],np.log1p(timing),f['x'][:,2],age]
    return dict(id=ids,age=age,controls=h,early=summarize(raw,pos[:,0]),grid=summarize(raw,pos[:,1]))


def run():
    OUT.mkdir(exist_ok=True)
    data={k:dict(block(k),key=k) for k in KEYS[1:]}
    ids=np.unique(np.concatenate([d['id'] for d in data.values()]))
    raw=pd.concat([z.loc[z.vehicle_id.isin(ids)&(z.time_step<=270)].copy()
                   for z in pd.read_csv(CSV,usecols=COLS,chunksize=50000)],ignore_index=True)
    raw=raw.sort_values(['vehicle_id','time_step']).reset_index(drop=True)
    for k,d in data.items():
        result=follow(raw,d)
        np.savez(OUT/(k+'.npz'),**result)
        for window in ['grid','early']:
            y=result[window]
            print(k,window,np.isfinite(y[:,:4]).all(1).sum(),flush=True)


if __name__=='__main__':
    run()
