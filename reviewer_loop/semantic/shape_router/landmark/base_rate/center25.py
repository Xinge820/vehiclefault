"""Separate follow-up control, using the unchanged B20 task objective and normal LR."""
from base25 import *
from train24 import evaluate
from recenter25 import decompose


@torch.no_grad()
def initialize(model,rows,ctx,i,dest):
    net=model.net
    w=net.head_hazard.weight
    left,right=net.moe.lora_b,net.moe.lora_a
    assert net.moe.scaling==8.
    W,B,A=[p.detach().cpu().numpy().astype(float) for p in [w.T,left,right]]
    base,b0,a=decompose(W,B,A)
    maps=8*b0.astype(float)@a.astype(float)@base.astype(float)
    err=np.max(abs((base+maps)-(W+8*B@A@W)))
    for p,q in [(w,base.T),(left,b0),(right,a)]:p.copy_(torch.from_numpy(q))
    summaries=[]
    for k in KEYS[1:]:
        d=rows[k]
        z,r=old('Anchor',i,k,d)
        pred=evaluate(model,d,ctx[k])
        np.testing.assert_array_equal(pred['router'],r)
        diff=abs(pred['forced']-z)
        def time(logits):
            S=np.exp(-np.logaddexp(0,logits[np.arange(len(r)),r].astype(float)).cumsum(1))
            return b.a.areas(S,b.EDGES)[1]
        dt=abs(time(pred['forced'])-time(z))
        summaries.append(dict(seed=i,schedule=k,map_error=err,mean_map=abs(maps.mean(0)).max(),
                      mean_logit=diff.mean(),max_logit=diff.max(),mean_time=dt.mean(),max_time=dt.max()))
        np.savez(dest/f'initial_{k}.npz',**pred)
    pd.DataFrame(summaries).to_csv(dest/'initial.csv',index=False)
    print('Centered',i,err,flush=True)
