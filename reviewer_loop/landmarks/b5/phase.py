"""Distribute B3 calendar phases across vehicles, preserving each four-epoch block."""
import hashlib
import argparse
import json
import numpy as np
import torch
import pandas as pd
from unittest.mock import patch
import rotate_center as core

def phase(vid):
    key=f'B5/20261216/{int(vid)}'.encode('ascii')
    return hashlib.sha256(key).digest()[0]%4

def partition(ids):
    splits=[]
    for j,vehicles in enumerate(ids):
        assert len(vehicles)==len(set(vehicles))
        slot=np.array([(j-phase(i))%4 for i in vehicles])
        splits.append([np.flatnonzero(slot==e) for e in range(4)])
        assert np.array_equal(np.sort(np.concatenate(splits[-1])),np.arange(len(vehicles)))
    for e in range(4):
        batch=np.concatenate([v[splits[j][e]] for j,v in enumerate(ids)])
        assert len(batch)==len(set(batch))
    return splits

def rearrange(d,calendars):
    ids=[d['train_id']]
    for j in range(1,4):
        with np.load(core.B3/'calendar'/f'fold{j}.npz') as f:
            ids.append(f['train_id'])
    splits=partition(ids)
    output=[]; summary=[]
    for e in range(4):
        chunks=[]
        for j,(data,event) in enumerate(calendars):
            assert len(ids[j])==len(event)
            idx=torch.as_tensor(splits[j][e],device=event.device)
            chunks.append(tuple(t.index_select(0,idx) for t in (*data,event)))
        values=tuple(torch.cat(parts,dim=0) for parts in zip(*chunks))
        output.append((values[:-1],values[-1]))
        summary.append(dict(epoch=e+1,n=len(values[-1]),events120=int((values[-1]&(values[-2]<=120)).sum()),
                            **{f'calendar_{j}':len(splits[j][e]) for j in range(4)}))
    assert sum(row['n'] for row in summary)==sum(map(len,ids))
    assert sum(row['events120'] for row in summary)==sum(int((r&(t[4]<=120)).sum()) for t,r in calendars)
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    pd.DataFrame(summary).to_csv(core.HERE/'phase_support.csv',index=False)
    return output

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--seeds',type=int,nargs='+',default=core.SEEDS)
    args=cli.parse_args()
    d,tr,va,cal,sha=core.cohorts()
    mixed=rearrange(d,cal)
    del cal
    torch.cuda.empty_cache()
    for seed in args.seeds:
        core.fit_one(seed,d,tr,va,mixed,sha,phased=True)
        torch.cuda.empty_cache()

if __name__=='__main__':main()
