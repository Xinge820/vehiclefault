"""Replay Scania historical hazard models on the original internal vehicle split."""
import argparse,csv,gc,re,sys
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from common import HERE,DATA,LIB,compare,rows_to,HEADER
sys.path.insert(0,str(LIB))
from exp import run_scania_update as hist
from exp import run_scania_svm_rnn_baselines_update as rnn
W=HERE/'weights/sequence'
METRICS=('c_index','ibs','td_auc','rmse','mae','rul_rmse','rul_mae')

def history(file):
    if '__' in file.stem or file.stem.endswith('_baseline_update'):
        source=LIB/'checkpoints'/(file.stem.split('__')[0] if '__' in file.stem else file.parent.name)/'scania_svm_gru_lstm_survival_results.csv'
        with source.open() as f: return next(csv.DictReader(f))
    folder=LIB/'checkpoints'
    if '_seed' in file.name: folder=folder/'multiseed'
    logs=sorted(f for f in folder.glob(file.stem+'_*.log') if re.fullmatch(r'\d{8}_\d{6}',f.stem[len(file.stem)+1:]))
    if not logs:return {}
    log=logs[-1].read_text(errors='replace')
    before=log.rsplit('--> [Save] Best Model',1)
    if len(before)!=2:return {}
    block=before[0].rsplit('[Val-Int] C-index:',1)[-1]
    if block==before[0]:return {}
    values=re.findall(r'(?:^\s*|(?:IBS|TD-AUC|(?:TTE |RUL )?RMSE|(?:TTE |RUL )?MAE):\s*)([\d.]+)',block)
    return dict(zip(METRICS,values))

def inputs(seed):
    state=torch.load(W/'preprocess_scania_baselines_seed42.pt',weights_only=False,map_location='cpu')
    prep=hist.ScaniaTransformerPreprocessor(patch_len=4,stride=4,max_patches=32)
    prep.diff_scaler.mean_=state['diff_scaler_mean']; prep.diff_scaler.scale_=state['diff_scaler_scale']
    prep.spec_vocab=state['spec_vocab']; prep.spec_num_classes={c:len(v) for c,v in prep.spec_vocab.items()}; prep.is_fitted=True
    df=pd.read_csv(DATA/'train_tte.csv'); spec=pd.read_csv(DATA/'train_specifications.csv')
    ids=list(set(df.vehicle_id)); tr,va=train_test_split(ids,test_size=.2,random_state=seed); va=set(va)
    chunks=pd.read_csv(DATA/'train_operational_readouts.csv',chunksize=100000)
    op=pd.concat([x[x.vehicle_id.isin(va)] for x in chunks],ignore_index=True)
    records=prep.build_vehicle_sequences(op,spec[spec.vehicle_id.isin(va)],df[df.vehicle_id.isin(va)],mode='train')
    assert len(records)==len(va)==4710
    return prep,records,df[df.vehicle_id.isin(tr)]

def main(device,seed):
    prep,records,train=inputs(seed)
    groups={}
    upstream=HERE/'weights/upstream'
    extra={
        1:['scania_patchtst_survival_bins50.pt','multiseed/scania_patchtst_seed1.pt','multiseed/scania_timesnet_seed1.pt','scania_timesnet_survival_bins50_1.pt','scania_itransformer_survival_bins50_1.pt','scania_lstm_bins50_1/scania_lstm_survival_baseline_update.pt','scania_lstm_bins50_2/scania_lstm_survival_baseline_update.pt'],
        2:['scania_patchtst_survival_bins50_2.pt','scania_itransformer_survival_bins50_2.pt','scania_timesnet_survival_bins50_2.pt','scania_gru_bins50_1/scania_gru_survival_baseline_update.pt'],
    }
    for f in (sorted(W.glob('scania_*.pt')) if seed not in extra else [upstream/x for x in extra[seed]]):
        if 'preproc' in f.name or f.stem.endswith('survival_best'):continue
        source_seed=24 if f.name in ('scania_itransformer_survival_best_update.pt','scania_timesnet_survival_best_update.pt') else 42
        if seed not in extra and source_seed!=seed:continue
        tag=f.parent.name+'__'+f.stem if f.stem.endswith('_baseline_update') and '__' not in f.stem else f.stem
        modelname=f.stem.split('_')[1]
        state=torch.load(f,map_location='cpu',weights_only=True,mmap=True)
        bins=len(state['head.bias'] if modelname in ('gru','lstm') else state['backbone.projection.bias'])
        if bins not in groups:
            times=train.length_of_study_time_step
            edges=np.percentile(times[train.in_study_repair==1],np.linspace(0,100,bins+1))
            edges[0]=0; edges[-1]=max(float(times.max()),edges[-1])+1.e-3
            ds=hist.ScaniaSurvivalDataset(records,edges,prep,'val',T_max=float(times.max()))
            groups[bins]=DataLoader(ds,batch_size=64,shuffle=False,collate_fn=hist.transformer_collate_fn_surv)
        loader=groups[bins]
        if modelname in ('lstm','gru'):
            model=rnn.RNNSurvivalModel(820,128,2,.3,bins,modelname)
        else:
            width=64 if modelname=='timesnet' else 128
            args=SimpleNamespace(d_model=width,n_heads=4,e_layers=2,d_ff=width*2,dropout=.2,embed='timeF',freq='h',top_k=5,num_kernels=6)
            cls={'timesnet':hist.TimesNetSurvModel,'patchtst':hist.PatchTSTSurvModel,'itransformer':hist.iTransformerSurvModel}[modelname]
            model=cls(args,820,32,bins)
            if modelname=='itransformer' and 'backbone.rul_head.0.weight' not in state:
                del model.backbone.rul_head
        model.load_state_dict(state,strict=True)
        print('strict',f.name,len(state),flush=True)
        model.to(device).eval()
        metrics=rnn.evaluate_metrics_dict(model,loader,device,'Val-Int')
        reference=history(f)
        rows=[]
        for k,val in metrics.items():
            n=len(records) if k in METRICS[:3] else sum(v['repair_flag'] for v in records)
            rows.append(compare(tag,seed,'原选模内部验证',n,k,val,reference.get(k,''),4 if k in METRICS[:3] else 2))
        rows_to(HERE/'parts'/(tag+'.csv'),HEADER,rows)
        del model,state
        gc.collect()
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--device',default='cuda')
    parser.add_argument('--seed',type=int,choices=[1,2,24,42],default=42)
    args=parser.parse_args(); main(args.device,args.seed)
