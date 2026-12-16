"""Post hoc E1 pairwise ranking with fixed upstream weights and timing contrasts."""
from final16 import *
from scipy.special import expit
from scipy.linalg import solve


def pair_step(x,score,left,right,y,pen):
    # Avoid a group-wide offset or a linear rescaling of the current risk.
    P=fit.project(x,score)
    diff=(x[left]-x[right])@P
    prob=expit(score[left]-score[right])
    gram=diff.T@(diff*(prob*(1-prob))[:,None])
    return .5*P@solve(gram+np.trace(gram)/pen*np.eye(x.shape[1]),diff.T@(y-prob),assume_a='pos')


def pairs(r,u,e,ids,seed):
    rng=np.random.default_rng(657+seed)
    candidates=[]
    soft=[]
    start=0
    for k in TRAIN:
        stop=start+len(block(k)['id'])
        idx=np.flatnonzero(r[start:stop]==1)+start
        assert len(np.unique(ids[idx]))==len(idx)
        ix,p=s.a.matrices(u[idx],e[idx])
        a,b=np.where(p)
        keep=rng.choice(len(a),min(32768,len(a)),replace=False)
        candidates.append(np.stack([idx[ix[a[keep]]],idx[b[keep]]]))
        pick=rng.choice(idx,size=(2,32768))
        soft.append(pick[:,pick[0]!=pick[1]])
        start=stop
    assert start==len(r)
    return np.hstack(candidates),np.hstack(soft)


def adapt(i):
    tr=fit.training(i)
    ck=torch.load(HERE/f'models/{MAIN}/run{i}/adapter.pt',map_location='cpu',weights_only=True)
    assert ck['source']==tr['meta']['source'] and ck['seed']==i
    st=ck['trunk']
    inputs={}
    states={}
    train=[]
    for k in TRAIN+KEYS:
        a,q,d=read(i,k,tr['meta'])
        state=transform(st,a,q)
        if k in TRAIN:train.append(state['x'].numpy())
        else:
            inputs[k]=d
            states[k]=state
    x=np.concatenate(train).astype(float)
    B,A=ck['B'].numpy(),ck['A'].numpy()
    D=8*B.astype(float)@A.astype(float)@tr['w']
    risk=x@(tr['w']+D[1]).mean(1)
    mask=tr['r']==1
    ids=tr['ids']
    hard,soft=pairs(tr['r'],tr['u'],tr['e'],ids,i)
    v=labels(tr)[0]
    for name,(l,r),y,pen in [('Rank',hard,1.,8),('SoftRank',soft,expit(v[soft[0]]-v[soft[1]]),512)]:
        assert (mask[l]&mask[r]&(ids[l]!=ids[r])).all()
        if name=='Rank':assert (tr['e'][l]&(tr['u'][l]<tr['u'][r])&(tr['u'][l]<=120)).all()
        ix=np.cumsum(mask)-1
        delta=pair_step(x[mask],risk[mask],ix[l],ix[r],y,pen)
        np.testing.assert_allclose((x[mask]@delta).mean(),0,atol=1e-9)
        L,R=fit.factor(D[1:2]+delta[None,:,None],tr['w'])
        b1,a1=B.copy(),A.copy()
        b1[1],a1[1]=L[0],R[0]
        root=HERE/'models'/name/f'run{i}'
        pred=HERE/'forced'/name/f'run{i}'
        for f in [root,pred]:f.mkdir(exist_ok=True,parents=True)
        path=root/'adapter.pt'
        if not path.exists():torch.save(dict(ck,arm=name,B=torch.from_numpy(b1),A=torch.from_numpy(a1)),path)
        saved=torch.load(path,map_location='cpu',weights_only=True)
        for arr,key in [(a1,'A'),(b1,'B')]:np.testing.assert_allclose(arr,saved[key].numpy(),atol=1e-6,rtol=0)
        for k,d in inputs.items():
            z=fit.forced(states[k],saved['B'].numpy(),saved['A'].numpy(),tr)
            ref,route=load(MAIN,i,k,d)
            np.testing.assert_array_equal(z[:,[0,2]],ref[:,[0,2]])
            f=pred/f'{k}.npz'
            if not f.exists():np.savez(f,id=d['id'],age=d['age'],router=route,forced=z)
            np.testing.assert_array_equal(load(name,i,k,d)[0],z)
        print(i,name,len(l),np.std(x[mask]@delta),flush=True)


if __name__=='__main__':
    for i in SEEDS:adapt(i)
