"""Exercise production datasets on the saved splits without training or selecting a model."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import audit
import run_scania_sur as current
import eval4downstream as evaluation
from src import train_scania_survival as legacy
from src.utils.lossfunction import calculate_expected_time, discrete_survival_nll_pure
from src.data.preprocess_scania4class import ScaniaTransformerPreprocessor


def score(z, edges, labels, last):
    # Feed identical synthetic predictions to the actual evaluator. No checkpoint selection.
    class Fixed(torch.nn.Module):
        def forward(self, xb, **kwargs):
            return {"hazard_logits": xb}
    j,d,y=labels
    dataset=torch.utils.data.TensorDataset(z.detach(),torch.ones_like(j),j,d.long(),y,last)
    loader=torch.utils.data.DataLoader(dataset,batch_size=1024)
    scores=evaluation.predict_and_eval(Fixed(),loader,"cpu",edges,is_internal=True)
    return np.array([scores[k] for k in ("c_index","ibs","td_auc","rul_rmse","rul_mae")])


def objective(z, edges, labels):
    j,d,y=labels
    centers=torch.tensor((edges[:-1]+edges[1:])/2,dtype=z.dtype)
    pred=calculate_expected_time(z,centers,edges[-1])
    nll=discrete_survival_nll_pure(z,j,d)
    rmse=(((pred-y)**2*d).sum()/d.sum()+1e-6).sqrt()
    hinge=(((y-pred).relu()**2*(1-d)).sum()/(1-d).sum()+1e-6).sqrt()
    loss=nll+.8*rmse+.15*hinge
    return torch.stack([nll,rmse,hinge,loss]).detach(),torch.autograd.grad(loss,z)[0]


def verify(ids,edges,h,df,op):
    # Use real readout timestamps as the sole patch channel. The label code
    # cannot depend on sensor values. Compare the full selected row indices too.
    groups=op.sort_values(['vehicle_id','time_step']).groupby('vehicle_id').time_step
    times={key:g.to_numpy(dtype='f') for key,g in groups}
    prep=ScaniaTransformerPreprocessor(patch_len=8,stride=8,max_patches=32)
    summaries=[]
    for key,vids in ids.items():
        group=df.loc[vids]
        t=group[audit.TIME].to_numpy()
        event=group[audit.EVENT].to_numpy()
        records=[dict(vid=i,tte=y,repair_flag=d,time_raw=times[i],seq=times[i][:,None])
                 for i,y,d in zip(vids,t,event)]
        if key=='train_vids':
            raw,flags=current.collect_landmark_label_times(records,prep,'last',42,1,'train')
            assert max(raw)==h
            np.testing.assert_array_equal(raw,t)
            np.testing.assert_array_equal(flags,event)
        # Archived training returned raw time, and clipped only the bin lookup.
        # Archived evaluation also clipped time, with the padded final edge.
        idx=(np.searchsorted(edges,np.minimum(t,h),side='right')-1).clip(0,len(edges)-2)
        old=(torch.as_tensor(idx),torch.tensor(event,dtype=torch.float32),torch.tensor(t,dtype=torch.float32))
        old_eval=torch.tensor(np.minimum(t,edges[-1]),dtype=torch.float32)
        z=torch.randn((len(vids),len(edges)-1),generator=torch.Generator().manual_seed(42)).sub_(3).requires_grad_()
        original,grad=objective(z,edges,old)
        data,eval_data=[],[]
        for start in range(0,len(records),256):
            batch=records[start:start+256]
            a=current.ScaniaSurvivalDataset(batch,prep,edges,T_max=h)
            b=legacy.ScaniaSurvivalDataset(batch,prep,edges,T_max=h)
            c=evaluation.ScaniaInternalSurvDataset(batch,h,prep,0.,edges)
            assert len(a)==len(b)==len(c)==len(batch)
            assert a.event_flags==b.event_flags==[v['repair_flag'] for v in batch]
            for n,v in enumerate(batch):
                x,m,j,d,vid,y=a[n]
                assert vid.item()==v['vid']
                seq=current.absolute_prefix(v,len(v['seq']),h)
                assert len(seq)==len(v['seq']) and np.shares_memory(seq,v['seq'])
                expected=prep.build_patches(v['seq'])
                assert torch.equal(x,torch.from_numpy(expected[0])) and torch.equal(m,torch.from_numpy(expected[1]))
                assert all(torch.equal(l,r) for l,r in zip(a[n],b[n]))
                assert all(torch.equal(l,r) for l,r in zip(c[n],(x,m,j,d,y,torch.as_tensor(v['time_raw'][-1]))))
                assert torch.equal(c[n][4],old_eval[start+n])
                data.append((j,d,y))
                eval_data.append(c[n][2:])
        new=tuple(torch.stack(col) for col in zip(*data))
        for before,after in zip(old,new):torch.testing.assert_close(before,after,rtol=0,atol=0)
        actual,new_grad=objective(z,edges,new)
        assert torch.equal(original,actual) and torch.equal(grad,new_grad)
        ej,ed,ey,last=map(torch.stack,zip(*eval_data))
        old_last=torch.tensor([times[i][-1] for i in vids])
        before=score(z,edges,(*old[:2],old_eval),old_last)
        after=score(z,edges,(ej,ed,ey),last)
        assert np.isfinite(before).all()
        np.testing.assert_array_equal(before,after)
        summaries.append(dict(split=key,vehicles=len(vids),events=int(event.sum()),records=sum(len(times[i]) for i in vids),
                         changed_prefix=int((last!=old_last).sum()),changed_bin=int((new[0]!=old[0]).sum()),
                         changed_flag=int((new[1]!=old[1]).sum()),changed_train_time=int((new[2]!=old[2]).sum()),
                         changed_eval_time=int((ey!=old_eval).sum()),max_metric_delta=float(abs(before-after).max()),
                         max_loss_delta=float((original-actual).abs().max()),max_gradient_delta=float((grad-new_grad).abs().max())))
        print('Verified',key,len(vids),flush=True)
    pd.DataFrame(summaries).to_csv(audit.HERE/'pipeline.csv',index=False)


if __name__=='__main__':
    audit.historic(verify)
