"""Training-only E1 update. Only one pre-existing low-rank adapter can change."""
from base17 import *
from scipy.special import expit
from scipy.linalg import solve
import time

MAIN='Near'
ARMS=[MAIN,'Cross','Axis','Within']


def band(n):
    return np.digitize(n,[13,25])


def training(i):
    root=STORE/f'run{i}'
    assert (root/'done').read_text()==digest(B16/f'models/Anchor/run{i}/adapter.pt')
    rows=[]
    for k in TRAIN:
        with np.load(root/f'{k}.npz') as f:
            d={key:f[key] for key in f}
        assert len(np.unique(d['id']))==len(d['id'])
        rows.append({j:x[d['r']==1] for j,x in d.items()})
    data={j:np.concatenate([d[j] for d in rows]) for j in rows[0]}
    data['schedule']=np.repeat(np.arange(4),[len(d['u']) for d in rows])
    assert not np.intersect1d(data['id'],np.concatenate([block(k)['id'] for k in KEYS])).size
    return data


def pairs(d,within,seed):
    rng=np.random.default_rng(853+seed)
    g=band(d['n'])
    rows=[]
    for k in range(4):
        ids=np.flatnonzero((d['schedule']==k)&(g>0))
        ix,p=s.a.matrices(d['u'][ids],d['event'][ids])
        p&=((g[ids[ix],None]==g[ids][None,:])==within)
        first,second=np.where(p)
        keep=rng.choice(len(first),size=min(32768,len(first)),replace=False)
        rows.append(np.stack([ids[ix[first[keep]]],ids[second[keep]]]))
    l,r=np.hstack(rows)
    assert np.all((d['id'][l]!=d['id'][r])&(d['schedule'][l]==d['schedule'][r]))
    assert np.all(d['event'][l]&(d['u'][l]<d['u'][r])&(d['u'][l]<=120))
    return l,r


def step(x,score,l,r,weight,axis=None):
    P=fit.project(x,score)
    if axis is not None:
        v=P@axis
        P=(v/np.linalg.norm(v))[:,None]
    diff=(x[l]-x[r])@P
    p=expit(score[l]-score[r])
    info=diff.T@(diff*(weight*p*(1-p))[:,None])
    lam=np.trace(info)/8
    return .5*P@solve(info+lam*np.eye(len(info)),diff.T@(weight*(1-p)),assume_a='pos')


def estimate(d,score,seed):
    x=d['x'].astype(float)
    g=band(d['n'])
    mask=g>0
    axis=ridge(x[mask],(g[mask]==1).astype(float)-(g[mask]==1).mean(),4096)
    l,r=pairs(d,False,seed)
    w=np.exp2(-np.abs(d['age'][l].astype(float)-d['age'][r])/12)
    a,b=pairs(d,True,seed)
    adjustments=dict(Near=step(x,score,l,r,w),Cross=step(x,score,l,r,1.),
                     Axis=step(x,score,l,r,w,axis),Within=step(x,score,a,b,np.exp2(
                     -np.abs(d['age'][a].astype(float)-d['age'][b])/12)))
    rows=[]
    for name,v in adjustments.items():
        y=x@v
        np.testing.assert_allclose(y.mean(),0,atol=1e-9)
        np.testing.assert_allclose((score-score.mean())@y/len(y),0,atol=1e-9)
        u,h=(a,b) if name=='Within' else (l,r)
        rows.append(dict(seed=seed,arm=name,pairs=len(u),mid_first=int((g[u]==1).sum()),
                         sd=y.std(),mid=y[g==1].mean(),long=y[g==2].mean(),short=y[g==0].mean()))
    return adjustments,rows


def load(arm,i,k,d):
    if arm not in ARMS:return original(arm,i,k,d)
    with np.load(ROOT/f'forced/{arm}/run{i}/{k}.npz') as f:
        for key in ('id','age'):np.testing.assert_array_equal(f[key],d[key])
        return f['forced'].astype(float),f['router']


def train(i):
    ck=checkpoint(i)
    d=training(i)
    ref=torch.load(source(i),map_location='cpu',weights_only=True)
    W=ref['state']['head_hazard.weight'].double().numpy().T
    A,B=ck['A'].numpy(),ck['B'].numpy()
    D=8*B[1].astype(float)@A[1].astype(float)@W
    risk=d['x']@(W+D).mean(1)
    updates,rows=estimate(d,risk,i)
    params={}
    for arm,v in updates.items():
        b1,a1=B.copy(),A.copy()
        left,right=fit.factor((D+v[:,None])[None],W)
        b1[1],a1[1]=left[0],right[0]
        path=ROOT/f'models/{arm}/run{i}/adapter.pt'
        path.parent.mkdir(exist_ok=True,parents=True)
        if not path.exists():torch.save(dict(ck,arm=arm,A=torch.from_numpy(a1),B=torch.from_numpy(b1)),path)
        saved=torch.load(path,map_location='cpu',weights_only=True)
        for name,arr in [('A',a1),('B',b1)]:
            np.testing.assert_allclose(arr,saved[name].numpy(),rtol=0,atol=1e-6)
        params[arm]=saved['B'].numpy(),saved['A'].numpy()
    for k in KEYS:
        q=torch.load(STORE/f'run{i}/{k}.pt',map_location='cpu',weights_only=True)
        data=block(k)
        refz,r=original('Anchor',i,k,data)
        for name,field in [('ids','id'),('age','age')]:np.testing.assert_array_equal(q[name].numpy(),data[field])
        np.testing.assert_array_equal(q['r'].numpy(),r)
        for arm,(bb,aa) in params.items():
            z=fit.forced(q,bb,aa,dict(ck=ref))
            np.testing.assert_array_equal(z[:,[0,2]],refz[:,[0,2]])
            path=ROOT/f'forced/{arm}/run{i}/{k}.npz'
            path.parent.mkdir(exist_ok=True,parents=True)
            if not path.exists():np.savez(path,id=data['id'],age=data['age'],forced=z,router=r)
            np.testing.assert_array_equal(load(arm,i,k,data)[0],z)
    print('Fitted',i,flush=True)
    return rows


if __name__=='__main__':
    report=[]
    for i in SEEDS:
        for _ in range(240):
            if (STORE/f'run{i}/done').exists():break
            time.sleep(1)
        report.extend(train(i))
        pd.DataFrame(report).to_csv(OUT/'train.csv',index=False)
