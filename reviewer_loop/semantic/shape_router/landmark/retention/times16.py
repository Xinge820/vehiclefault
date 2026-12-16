"""Supplement only. Refit TimesNet's existing projection with the same auxiliary scores."""
from base16 import *
from probe16 import labels
from times14 import inputs,shift_level,predict10
from retain16 import load
from final16 import MAIN

NAMES=('TimesLevel','TimesProfile')


@torch.no_grad()
def adapt(i,data):
    model=predict10.Model('Times9',i)
    layer=model.base.net.backbone.projection
    rows=[]
    hook=layer.register_forward_pre_hook(lambda _,args:rows.append(args[0].detach()))
    try:
        for k in TRAIN:model(*data[k])
    finally:hook.remove()
    x=torch.cat(rows).double()
    rows.clear()
    u,e,ids=[np.concatenate([block(k)[j] for k in TRAIN]) for j in ['u','event','id']]
    level,timing,_=labels(dict(ids=ids))
    assert len(x)==len(ids) and not np.intersect1d(ids,np.concatenate([block(k)['id'] for k in KEYS])).size
    W=layer.weight.T.double()
    b0=layer.bias.double()+model.base.offset.double()
    old=x@W+b0
    G=(x.T@x).cpu().numpy()
    def reg(target,pen):
        b=(x.T@target).cpu().numpy()
        return torch.from_numpy(np.linalg.solve(G+np.eye(len(G))*np.trace(G)/pen,b)).cuda()
    half=.5*reg(torch.from_numpy(level).cuda()-old.mean(1),4096)
    ones=reg(torch.ones_like(old[:,0]),1024)
    level_shift=shift_level((old+(x@half)[:,None]).cpu().numpy(),*targets(u,e))
    new=W.mean(1)+half+level_shift*ones
    ref=x@W.mean(1)
    score=x@new
    ratio=ref.std()/score.std()
    adjusted=W+(ratio*new-W.mean(1)+(ref.mean()-ratio*score.mean())*ones)[:,None]
    delta=torch.from_numpy(timing).cuda()-(old-old.mean(1,keepdim=True))
    full=adjusted+.5*reg(delta,4096)
    for k in KEYS:
        S=model(*data[k])['S']
        with np.load(predict10.source('Times9',i)/f'predictions/Times9/run{i}/{k}.npz') as ref:
            np.testing.assert_allclose(S,ref['S'],atol=1e-6,rtol=0)
            d=block(k)
            for j in ['id','age']:np.testing.assert_array_equal(ref[j],d[j])
    for name,w in zip(NAMES,[adjusted,full]):
        root=HERE/f'models/{name}/run{i}'
        root.mkdir(parents=True,exist_ok=True)
        path=root/'projection.pt'
        if not path.exists():torch.save(w.T.float().cpu(),path)
        saved=torch.load(path,weights_only=True,map_location='cpu')
        torch.testing.assert_close(saved,w.T.float().cpu(),rtol=0,atol=1e-6)
        layer.weight.copy_(saved)
        for k in KEYS:
            S=model(*data[k])['S']
            path=root/f'{k}.npz'
            d=block(k)
            if not path.exists():np.savez(path,id=d['id'],age=d['age'],S=S)
            with np.load(path) as f:np.testing.assert_allclose(S,f['S'],atol=1e-6,rtol=0)
    print('verified',i,flush=True)


def score():
    data=s.cohorts()
    w=s.grid.paired_weights(data)
    rows,points,draws=[],{},{}
    for k,d in data.items():
        for i in SEEDS:
            preds={MAIN:predictions(*load(MAIN,i,k,d),d)}
            for arm in NAMES:
                with np.load(HERE/f"models/{arm}/run{i}/{k}.npz") as f:
                    for j in ("id","age"):np.testing.assert_array_equal(f[j],d[j])
                    _,mu,S=s.a.areas(f["S"],s.a.END)
                ibs=s.a.trapezoid(d["wc"]*S**2+d["ws"]*(1-S)**2,s.a.END,axis=1)/108
                preds[arm]=(-mu,1-S[:,-1],ibs)
            for arm,pred in preds.items():
                for band in ("all","middle"):
                    v,draw=s.values(d,d["bands"][band],pred,w[k] if k!="plan" else None)
                    points[k,i,band,arm]=v
                    draws[k,i,band,arm]=draw
                    rows.append(dict(schedule=k,seed=i,band=band,arm=arm,**dict(zip(s.COLS,v))))
    pd.DataFrame(rows).to_csv(OUT/"times_detail.csv",index=False)
    freq=np.random.default_rng(8134).multinomial(6,np.full(6,1/6),size=1000)/6
    results=[]
    for band in ("all","middle"):
        def matrix(d,arm):
            return np.stack([np.mean([d[k,i,band,arm] for k in KEYS[1:]],axis=0) for i in SEEDS])
        for arm in NAMES:
            model,control=matrix(points,MAIN),matrix(points,arm)
            samples=matrix(draws,MAIN)-matrix(draws,arm)
            for j,m in enumerate(s.COLS):
                d=(model-control)[:,j]
                v,_=interval(d,samples[:,j],freq)
                results.append(dict(control=arm,band=band,metric=m,model=model[:,j].mean(),
                                    baseline=control[:,j].mean(),wins=(d>0 if j<2 else d<0).sum(),**v))
    df=pd.DataFrame(results)
    df.to_csv(OUT/"times.csv",index=False)
    print(df.round(6).to_string(index=False))


if __name__=='__main__':
    if '--score' not in sys.argv:
        data=dict(inputs())
        for i in SEEDS:adapt(i,data)
    score()
