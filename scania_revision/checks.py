"""Unit checks for the observation mask, teacher, survival likelihood and data isolation."""
from train import torch, np, PILOT, HERE, objective, K, DELTA, HORIZON
from neural import targets
from scania import ScaniaTeacher,canonicalize,unpack
from teacher import statistics
from src.utils.lossfunction import discrete_survival_nll_pure
from survey import split
from sklearn.metrics import normalized_mutual_info_score

def check_losses():
    t=np.array([.2,11.,12.,12.2,17.,48.,120.,120.2,150.,11.99,120.])
    event=np.array([0,1,1,1,0,0,1,1,0,0,0],bool)
    a,b=targets(t,event)
    a,b,time=[torch.tensor(v,dtype=torch.float32) for v in (a==1,b,t)]
    z=torch.randn(len(t),K,requires_grad=True)
    nll,reg=objective(z,a,b,time)
    loss=[]
    for i,elapsed in enumerate(t):
        h=z[i].sigmoid()
        if event[i] and elapsed<=HORIZON:
            k=int(np.ceil(elapsed/DELTA))-1
            prob=(1-h[:k]).prod()*h[k]
        else:
            k=min(K,int(elapsed//DELTA))
            prob=(1-h[:k]).prod()
        loss.append(-prob.log())
    torch.testing.assert_close(nll,torch.stack(loss).mean())
    (nll+reg*.5).backward()
    assert (z.grad[[0,9]]==0).all() and torch.isfinite(z.grad).all()
    assert torch.equal(z.grad[4,1:],torch.zeros(K-1))
    # Original NLL for any event bin and a censor at a completed endpoint.
    ix=[1,2,3,5,6,7,8,10]
    orig=discrete_survival_nll_pure(z[ix],torch.tensor([0,0,1,3,9,9,9,9]),b[ix].sum(1))
    torch.testing.assert_close(objective(z[ix],a[ix],b[ix],time[ix])[0],orig)
    assert objective(z,a,0*b,time)[1].item()==0
    print('Discrete likelihood, gradients, no-event batch, exact/interior censoring, horizon and event boundaries passed.')

def check_data():
    data=np.load(PILOT/'development.npz')
    _,sets=split()
    assert set(data['train_id'])<=sets.train and set(data['val_id'])<=sets.selection_val
    teacher=ScaniaTeacher()
    for group in ['train','val']:
        x=torch.tensor(data[group+'_x'])
        n=torch.tensor(data[group+'_timing'][:,0]).long()
        mask=torch.arange(x.size(1))[None,:]<n[:,None]
        xp,mp=canonicalize(x,mask)
        if group=='train':
            teacher.fit(xp)
            print('train median, robust scale',teacher.center,teacher.scale)
        ids,stat=teacher(*unpack(xp))
        print(group,'counts',ids.bincount(minlength=3),'NMI with valid count',normalized_mutual_info_score(n,ids))
        for l,h in [(4,7),(8,15),(16,23),(24,31),(32,32)]:
            print(l,h,ids[(n>=l)&(n<=h)].bincount(minlength=3).tolist())
        # Preserve all observed values, change padding side, length, values.
        noisy=x.masked_fill(~mask[:,:,None],999.)
        padded=torch.cat([torch.full_like(x[:,:5],-131.),noisy],1)
        valid=torch.cat([torch.zeros_like(mask[:,:5]),mask],1)
        yp,ym=canonicalize(padded,valid)
        assert torch.equal(xp,yp) and torch.equal(mp,ym)
        alt,stats=teacher(padded,valid)
        assert torch.equal(ids,alt)
        torch.testing.assert_close(stat,stats,atol=5e-5,rtol=1e-4)
        # Static specs, age, intervals, global counter differences are not teacher inputs.
        alt_x=x.clone()
        alt_x[:,:,:2]=42
        alt_x[:,:,99:-16]=17
        alt_x[:,:,-8:]=-17
        torch.testing.assert_close(stat,teacher(alt_x,mask)[1])
        assert torch.isfinite(stat).all()
    print('All observed vehicles checked. Padding and excluded channel changes preserve scores and teacher classes.')
if __name__=='__main__':
    torch.manual_seed(42)
    check_losses()
    check_data()

