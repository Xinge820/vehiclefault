"""Evaluate the Table 8 checkpoints using both versions of the archived scoring code."""
import argparse
import importlib.util
import json
import hashlib
from sequence import HERE, W, hist, rnn, inputs, torch, DataLoader, SimpleNamespace, np
from pathlib import Path

UP=HERE/'weights/upstream'
MODEL_NAMES=['TimesNet','PatchTST','iTransformer','LSTM','GRU']
KEYS=['c_index','ibs','td_auc','rmse','mae']
RUNS = {
    42: [W/'scania_timesnet_seed42.pt',W/'scania_patchtst_survival_bins50_42.pt',W/'scania_itransformer_survival_bins50_42.pt',
         W/'scania_lstm_bins50_42__scania_lstm_survival_baseline_update.pt',W/'scania_gru_bins50__scania_gru_survival_baseline_update.pt'],
    1: [UP/'scania_timesnet_survival_bins50_1.pt',UP/'scania_patchtst_survival_bins50.pt',UP/'scania_itransformer_survival_bins50_1.pt',
        UP/'scania_lstm_bins50_1/scania_lstm_survival_baseline_update.pt',None],
    2: [UP/'scania_timesnet_survival_bins50_2.pt',UP/'scania_patchtst_survival_bins50_2.pt',UP/'scania_itransformer_survival_bins50_2.pt',
        UP/'scania_lstm_bins50_2/scania_lstm_survival_baseline_update.pt',UP/'scania_gru_bins50_1/scania_gru_survival_baseline_update.pt'],
}
A_PATH=HERE/'source/evaluate_conditional_original.py'

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()

def get_net(family,state):
    name=family.lower()
    if family in ('GRU','LSTM'):
        net=rnn.RNNSurvivalModel(820,128,2,.3,50,name)
    else:
        width=64 if name=='timesnet' else 128
        args=SimpleNamespace(d_model=width,n_heads=4,e_layers=2,d_ff=2*width,dropout=.2,embed='timeF',freq='h',top_k=5,num_kernels=6)
        cls={'timesnet':hist.TimesNetSurvModel,'patchtst':hist.PatchTSTSurvModel,'itransformer':hist.iTransformerSurvModel}[name]
        net=cls(args,820,32,50)
        if name=='itransformer' and 'backbone.rul_head.0.weight' not in state: del net.backbone.rul_head
    net.load_state_dict(state,strict=True)
    return net

def run(device):
    spec=importlib.util.spec_from_file_location('historical_conditional_evaluator',A_PATH)
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    outdir=HERE/'runs_table8';outdir.mkdir(exist_ok=True)
    for split in (42,1,2):
        prep,records,train=inputs(split)
        times=train.length_of_study_time_step
        edges=np.percentile(times[train.in_study_repair==1],np.linspace(0,100,51))
        edges[0]=0;edges[-1]=float(times.max())+.001
        data=hist.ScaniaSurvivalDataset(records,edges,prep,'val',T_max=float(times.max()))
        loader=DataLoader(data,batch_size=64,shuffle=False,collate_fn=hist.transformer_collate_fn_surv)
        for seed,paths in RUNS.items():
            for name,path in zip(MODEL_NAMES,paths):
                actual_split=1 if name=='LSTM' and seed==2 else seed
                if split!=actual_split or path is None:continue
                state=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
                model=get_net(name,state).to(device).eval()
                vals={}
                for label,fn in [('conditional',old.evaluate_metrics_dict),('tail',rnn.evaluate_metrics_dict)]:
                    vals[label]=fn(model,loader,device,'Val-Int')
                result=dict(checkpoint=path.relative_to(HERE).as_posix(),sha256=digest(path),actual_split_seed=split,label_seed=seed,n=len(records),
                    failures=int(sum(r['repair_flag'] for r in records)),strict=True,torch=torch.__version__,device=str(device),metrics=vals)
                (outdir/f'{name}_{seed}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
                print('completed',name,seed,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');run(p.parse_args().device)
