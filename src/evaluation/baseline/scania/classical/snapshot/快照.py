"""Rebuild the original vehicle-level random snapshots in batches of complete vehicles."""
import sys
from pathlib import Path
import contextlib
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
SOURCE=HERE/'source'
sys.path.insert(0,str(SOURCE))
from data_provider import preprocess_scania4class as prep
import 历史评估 as hist


def snapshots(cache):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    d=ROOT/'dataset/scania'; labels=pd.read_csv(d/'train_tte.csv');spec=pd.read_csv(d/'train_specifications.csv');raw=pd.read_csv(d/'train_operational_readouts.csv')
    builder=prep.ScaniaTransformerPreprocessor(patch_len=4,stride=4,max_patches=32)
    builder.fit(raw[[prep.VID_COL,prep.TIME_COL,*prep.COUNTER_COLS]],spec)
    ids=sorted(set(raw[prep.VID_COL]).intersection(labels[prep.VID_COL])); assert len(ids)==23550
    splits={};save={};rngs={}
    for seed in (1,2,42):
        a,b=train_test_split(list(set(ids)),test_size=.2,random_state=seed);splits[seed]=set(a)
        for fold,size,rs in [('train',len(a),seed),('val',len(b),seed+1)]:
            key=(seed,fold);rngs[key]=np.random.RandomState(rs);save[key]=[]
    for start in range(0,len(ids),700):
        chunk=ids[start:start+700];group=raw[raw[prep.VID_COL].isin(chunk)]
        with open(os.devnull,'w') as out,contextlib.redirect_stdout(out):
            records=builder.build_vehicle_sequences(group,spec[spec[prep.VID_COL].isin(chunk)],labels[labels[prep.VID_COL].isin(chunk)],mode='train')
        for rec in records:
            vid=int(rec['vid']);seq=rec['seq'];times=rec['time_raw']; event=int(rec['repair_flag']==1); last=float(times[-1]);total=float(rec['tte']) if event else last
            for seed in splits:
                key=(seed,'train' if vid in splits[seed] else 'val');j=rngs[key].randint(0,len(times));remaining=total-float(times[j]);
                save[key].append((seq[j].copy(),float(remaining if remaining>0 else 1),event,vid,seq[-1].copy() if key[1]=='val' else None,total,last))
        print('vehicles',start+len(chunk),flush=True)
    for (seed,fold),rows in save.items():
        x,t,e,vid,xlast,total,last=zip(*rows); assert len(rows)==(18840 if fold=='train' else 4710)
        extra=dict(xlast=np.array(xlast,'f'),total=np.array(total,'f'),last=np.array(last,'f')) if fold=='val' else {}
        np.savez(cache/f'{seed}_{fold}.npz',x=np.array(x,'f'),t=np.array(t,'f'),e=np.array(e,'f'),vid=vid,**extra)

if __name__=='__main__':snapshots(sys.argv[1])
