"""Label-free single-model replay. Extra dispatch comparisons are diagnostic only."""
import argparse
from pathlib import Path
from unittest.mock import patch
import joblib
import torch
import numpy as np
import pandas as pd
from data13 import HERE,CACHE,KEYS,COLS,read_prefixes,history
from fit13 import adapter,b,ARMS,fit10,restore,stamp,SEEDS,FIRST
from predict7 import channels,canonicalize


class Model:
    def __init__(self,arm,seed):
        self.arm=arm
        self.teacher=joblib.load(CACHE/'teacher.joblib')
        self.load(seed)

    def load(self,seed):
        root=HERE/'models'/self.arm/f'run{seed}'
        ck=b.dual.checkpoint(root)
        meta=b.dual.record(root)
        assert ck['seed']==seed==meta['seed'] and ck['arm']==self.arm==meta['arm']
        assert ck['epoch']==meta['epoch'] and ck['sha']==meta['sha']
        assert ck['config']==meta['config']==stamp(self.arm) and meta['replay_max']<=1e-6
        if not hasattr(self,'net'):
            self.net,_=fit10.make('Coord',None,ck['center'].cuda(),ck['scale'].cuda(),False)
            adapter.install(self.net,*ARMS[self.arm])
        else:
            for k in ('center','scale'):
                torch.testing.assert_close(getattr(self.net.rformer,k+'8').cpu(),ck[k],rtol=0,atol=0)
        restore(self.net,True,ck)
        self.offset=ck['offset'].cuda()

    @torch.no_grad()
    def __call__(self,x,extra,valid,ids,age,readouts,diagnostic=False):
        shape=history(readouts,ids,age)
        ctx,ref=self.teacher.transform(shape,ARMS[self.arm][0])
        if len(ctx)!=len(x) or not np.array_equal(np.rint(np.expm1(shape.base[:,2])),valid.sum(1)):
            raise ValueError('History counts differ')
        # Require the raw chronology to match the model input, even when counts agree.
        visible=readouts[readouts.time_step<=readouts.vehicle_id.map(pd.Series(age,index=ids))]
        groups=visible.sort_values(['vehicle_id','time_step']).groupby('vehicle_id').time_step
        times=groups.apply(lambda a:a.values[-32:]).reindex(ids)
        np.testing.assert_allclose(np.expm1(x[:,:,0][valid]),np.concatenate(times.to_numpy()),rtol=0,atol=1.e-4)
        raw,m=channels(x,extra,valid)
        patches,mask=canonicalize(raw,m)
        context=torch.from_numpy(ctx).to(raw.device)
        zs,routes,alternative=[],[],[]
        net=self.net
        for p,v,c in zip(patches.split(128),mask.split(128),context.split(128)):
            if diagnostic:
                # Cache the fused patches. All three interventions share the original
                # query, gate probabilities and pooling weights, only LoRA indices vary.
                called=[]
                original=net.moe.forward_routed
                def record(features,prob):
                    called.append((features,prob))
                    return original(features,prob)
                with patch.object(net.moe,'forward_routed',record):
                    out,z=adapter.forward(net,p,v,self.offset,c)
                [(features,prob)]=called
                assert torch.equal(prob.argmax(1).reshape(len(p),-1)[:,0],out['top1'].reshape(-1))
                values=[]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    for j in range(3):
                        q=torch.zeros_like(prob)
                        q[:,j]=1
                        f=original(features,q).reshape(len(p),p.shape[1],-1)
                        pooled=(f*out['pool_weights'].unsqueeze(-1)).sum(1)
                        values.append(net.head_hazard(pooled).float()+self.offset)
                matrix=torch.stack(values,1)
                actual=matrix[torch.arange(len(p),device=p.device),out['top1'].flatten()]
                torch.testing.assert_close(actual,z,atol=1.e-6,rtol=0)
                alternative.append(matrix)
            else:
                out,z=adapter.forward(net,p,v,self.offset,c)
            assert out['teacher_target'] is None
            zs.append(z)
            routes.append(out['top1'])
        S=torch.nn.functional.logsigmoid(-torch.cat(zs).double()).cumsum(1).exp().cpu().numpy()
        result=dict(id=ids,age=age,S=S,router=torch.cat(routes).cpu().numpy(),
                    risk120=1-S[:,-1],rmst120=b.a.restricted_mean(S),shape_available=shape.valid)
        if diagnostic:
            result.update(forced=torch.cat(alternative).cpu().numpy(),target=ref,ctx=ctx)
        return result


def check(arms):
    data={}
    for k in KEYS:
        d=b.block(k,True)
        with np.load(b.BASE/(k+'.npz')) as f:
            for field in ('age','id'):
                np.testing.assert_array_equal(d[field],f[field])
            data[k]=(d['x'],f['x'],d['valid'],d['id'],d['age'])
    raw=read_prefixes(pd.concat([pd.Series(v[4],index=v[3]) for v in data.values()],axis=1).max(axis=1))
    rows=[]
    for arm in arms:
        seeds=FIRST if arm=='Other' else SEEDS
        model=Model(arm,seeds[0])
        for seed in seeds:
            if seed!=seeds[0]:
                model.load(seed)
            dest=HERE/'forced'/arm/f'run{seed}'
            dest.mkdir(parents=True,exist_ok=True)
            for k,inputs in data.items():
                a=model(*inputs,raw,diagnostic=True)
                with np.load(CACHE/f'{ARMS[arm][0]}_{k}.npz') as ref:
                    np.testing.assert_array_equal(ref['x'],a['ctx'])
                with np.load(HERE/'predictions'/arm/f'run{seed}'/(k+'.npz')) as old:
                    for field in ('id','age','router'):
                        np.testing.assert_array_equal(old[field],a[field])
                    np.testing.assert_array_equal(old['teacher'],a['target'])
                    diff=np.abs(a['S']-old['S']).max()
                    md=np.abs(a['rmst120']-b.a.restricted_mean(old['S'])).max()
                    assert diff<=1e-6 and md<=1.2e-4
                path=dest/(k+'.npz')
                if path.exists():
                    with np.load(path) as f:
                        np.testing.assert_array_equal(f['forced'],a['forced'])
                else:
                    np.savez(path,**{j:a[j] for j in ('id','age','forced','router','target')})
                rows.append(dict(arm=arm,seed=seed,schedule=k,n=len(a['S']),curve_max=diff,rmst_max=md))
            print('Checked',arm,seed,flush=True)
        del model
        torch.cuda.empty_cache()
    dest=HERE/'reports'
    dest.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/'replay.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--arm',choices=ARMS)
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--input',type=Path)
    p.add_argument('--readouts',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.check:
        check([args.arm] if args.arm else ['Parts','Other'])
    elif args.arm and args.seed is not None and args.input and args.readouts and args.output:
        model=Model(args.arm,args.seed)
        with np.load(args.input) as f:
            pred=model(*(f[k] for k in ('x','extra','valid','id','age')),pd.read_csv(args.readouts,usecols=COLS))
        with args.output.open('xb') as file:
            np.savez(file,**pred)
    else:
        p.error('Use --check or --arm, --seed, --input, --readouts, --output')
