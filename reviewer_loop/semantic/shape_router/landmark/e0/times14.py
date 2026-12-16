"""Additional TimesNet comparison. Same auxiliary scores, half step and moment restoration."""
from fit14 import HERE,OUT,KEYS,TRAIN,SEEDS,b,targets
from fit14 import np,pd,torch,block
from transfer14 import shift_level
from score14 import s,raw,predictions,CANDIDATE,interval
import predict10


def inputs():
    for k in TRAIN+KEYS:
        d=block(k,True)
        with np.load(b.BASE/(k+'.npz')) as f:
            for key in ('id','age'):
                np.testing.assert_array_equal(d[key],f[key])
            yield k,(d['x'],f['x'],d['valid'])


@torch.no_grad()
def fit(i,data):
    model=predict10.Model('Times9',i)
    layer=model.base.net.backbone.projection
    rows=[]
    def capture(module,args):
        rows.append(args[0].detach())
    hook=layer.register_forward_pre_hook(capture)
    try:
        for k in TRAIN:model(*data[k])
    finally:hook.remove()
    x=torch.cat(rows).double()
    rows.clear()
    weight=layer.weight.double().mean(0)
    bias=(layer.bias.double()+model.base.offset.double()).mean()
    u,e,ids=[np.concatenate([block(k)[key] for k in TRAIN]) for key in ['u','event','id']]
    with np.load(HERE/'auxiliary.npz') as f:
        np.testing.assert_array_equal(f['id'],ids)
        target=torch.from_numpy(f['z'].mean(1)).cuda()
    assert len(x)==len(target)
    risk=x@weight
    gram=(x.T@x).cpu().numpy()
    trace=np.trace(gram)
    eye=np.eye(len(gram))
    def solve(v,scale):
        co=np.linalg.solve(gram+(trace/scale)*eye,(x.T@v).cpu().numpy())
        return torch.from_numpy(co).cuda()
    half=.5*solve(target-risk-bias,512)
    ones=solve(torch.ones_like(risk),1024)
    logits=(x@layer.weight.double().T+layer.bias.double()+model.base.offset.double()+ (x@half)[:,None]).cpu().numpy()
    level=shift_level(logits,*targets(u,e))
    new=weight+half+ones*level
    val=x@new
    ratio=risk.std()/val.std()
    change=new-weight+(ratio-1)*new+(risk.mean()-ratio*val.mean())*ones
    adjusted=layer.weight+change.float()[None,:]
    output=HERE/'models/TimesAux'/f'run{i}'
    output.mkdir(parents=True,exist_ok=True)
    file=output/'projection.pt'
    if not file.exists():torch.save(adjusted.cpu(),file)
    saved=torch.load(file,weights_only=True,map_location='cpu')
    torch.testing.assert_close(saved,adjusted.cpu(),rtol=0,atol=1e-6)
    for k in KEYS:
        d=block(k)
        S=model(*data[k])['S']
        with np.load(predict10.source('Times9',i)/f'predictions/Times9/run{i}/{k}.npz') as orig:
            for j in ('id','age'):np.testing.assert_array_equal(orig[j],d[j])
            np.testing.assert_allclose(S,orig['S'],atol=1e-6,rtol=0)
    layer.weight.copy_(saved)
    for k in KEYS:
        d=block(k)
        S=model(*data[k])['S']
        file=output/f'{k}.npz'
        if not file.exists():np.savez(file,id=d['id'],age=d['age'],S=S)
        with np.load(file) as prev:np.testing.assert_allclose(S,prev['S'],atol=1e-6,rtol=0)
    print('TimesAux',i,layer.in_features,float(ratio),flush=True)


def score():
    data=s.cohorts()
    w=s.grid.paired_weights(data)
    rows,points,draws=[],{},{}
    for k in KEYS:
        d=data[k]
        for i in SEEDS:
            with np.load(HERE/f'models/TimesAux/run{i}/{k}.npz') as f:
                for name in ('id','age'):np.testing.assert_array_equal(f[name],d[name])
                S=f['S']
            _,mu,S=s.a.areas(S,s.a.END)
            ibs=s.a.trapezoid(d['wc']*S**2+d['ws']*(1-S)**2,s.a.END,axis=1)/108
            for arm,pred in [('TimesAux',(-mu,1-S[:,-1],ibs)),(CANDIDATE,predictions(*raw(CANDIDATE,i,k,d),d))]:
                for band in ['all','middle']:
                    v,draw=s.values(d,d['bands'][band],pred,w[k] if k!='plan' else None)
                    points[k,i,band,arm]=v
                    draws[k,i,band,arm]=draw
                    rows.append(dict(schedule=k,seed=i,band=band,arm=arm,**dict(zip(s.COLS,v))))
    pd.DataFrame(rows).to_csv(OUT/'times_detail.csv',index=False)
    freq=np.random.default_rng(8134).multinomial(6,np.full(6,1/6),size=1000)/6
    summary=[]
    for band in ['all','middle']:
        def matrix(d,arm):
            return np.stack([np.mean([d[k,i,band,arm] for k in KEYS[1:]],axis=0) for i in SEEDS])
        model,control=[matrix(points,a) for a in [CANDIDATE,'TimesAux']]
        samples=matrix(draws,CANDIDATE)-matrix(draws,'TimesAux')
        for j,m in enumerate(s.COLS):
            d=(model-control)[:,j]
            v,_=interval(d,samples[:,j],freq)
            summary.append(dict(band=band,metric=m,model=model[:,j].mean(),baseline=control[:,j].mean(),
                                wins=(d>0 if j<2 else d<0).sum(),**v))
    df=pd.DataFrame(summary)
    df.to_csv(OUT/'times.csv',index=False)
    print(df.round(6).to_string(index=False))


if __name__=='__main__':
    import sys
    if '--score' not in sys.argv:
        data=dict(inputs())
        for i in SEEDS:fit(i,data)
    score()
