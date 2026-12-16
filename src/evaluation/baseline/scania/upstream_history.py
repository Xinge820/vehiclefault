"""Evaluate additional upstream historical releases with the dated evaluation sources."""
import sys,re,gc
from types import SimpleNamespace
import torch,pandas as pd,numpy as np
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from common import HERE,DATA,LIB,compare,rows_to,HEADER
sys.path.insert(0,str(LIB))
from source import attention
sys.modules["layers.SelfAttention_Family"] = attention
from source import run_uniform_4a398d6 as uniform, run_quantile_3d2110f as quant
from source.preprocess_quantile_3d2110f import ScaniaTransformerPreprocessor as OlderPrep
from sequence import inputs

def run_one(p,records,prep,edges,seed,log,quantile=False):
    code=quant if quantile else uniform
    state=torch.load(p,weights_only=True,mmap=True,map_location='cpu')
    timesnet='timesnet' in p.name
    cls=code.TimesNetSurvModel if timesnet else code.iTransformerSurvModel
    d=SimpleNamespace(d_model=128,n_heads=4,e_layers=2,d_ff=256,dropout=.3,pred_len=0,top_k=5,num_kernels=6,embed='timeF',freq='h')
    ds=code.ScaniaSurvivalDataset(records,edges if quantile else 30,prep,mode='val',T_max=510.)
    inp=ds[0][0].shape[-1]
    model=cls(d,inp,32,30)
    if not timesnet and 'backbone.rul_head.0.weight' not in state: del model.backbone.rul_head
    model.load_state_dict(state,strict=True); model.to('cuda').eval()
    loader=DataLoader(ds,batch_size=64,shuffle=False,collate_fn=code.transformer_collate_fn_surv)
    val=code.evaluate_c_index_only(model,loader,'cuda','Val-Int')
    txt=log.read_text(errors='replace')
    refs=re.findall(r'Best Model \(C: ([0-9.]+)\)',txt)
    historical=refs[-1] if refs else ''
    name=p.stem+'_upstream'
    rows_to(HERE/'parts'/(name+'.csv'),HEADER,[compare(name,seed,'历史内部验证，固定抽取3000辆',3000,'c_index',val,historical,4)])
    print(p.name,val,seed,historical,flush=True)

def main():
    cp=HERE/'weights/upstream'; logs=LIB/'checkpoints'
    for seed,files in [(24,['scania_timesnet_survival_best','scania_itransformer_survival_best_1212']),(42,['scania_best'])]:
        prep,v,train=inputs(seed)
        for name in files:
            log=LIB/'timesnet_surv_scania.log' if name.startswith('scania_timesnet') else sorted(logs.glob(name+'_2*.log'))[-1]
            run_one(cp/(name+'.pt'),v,prep,None,seed if seed==24 else '42（复测，训练未核实）',log)
        del v; gc.collect()
    old=OlderPrep(patch_len=16,stride=16,max_patches=32)
    # This historical version allocated a distinct unknown-category slot per spec.
    state=torch.load(HERE/'weights/sequence/preprocess_scania_baselines_seed42.pt',weights_only=False,map_location='cpu')
    old.diff_scaler.mean_=state['diff_scaler_mean']; old.diff_scaler.scale_=state['diff_scaler_scale']
    old.spec_vocab={c:{label:i+1 for label,i in mapping.items()} for c,mapping in state['spec_vocab'].items()}
    old.spec_num_classes={c:len(mapping)+1 for c,mapping in old.spec_vocab.items()}; old.is_fitted=True
    df=pd.read_csv(DATA/'train_tte.csv'); spec=pd.read_csv(DATA/'train_specifications.csv')
    tr,val=train_test_split(list(set(df.vehicle_id)),random_state=42,test_size=.2)
    chunks=pd.read_csv(DATA/'train_operational_readouts.csv',chunksize=100000)
    op=pd.concat([c[c.vehicle_id.isin(val)] for c in chunks],ignore_index=True)
    v=old.build_vehicle_sequences(op,spec[spec.vehicle_id.isin(val)],df[df.vehicle_id.isin(val)],mode='train')
    edges=np.percentile(df[df.in_study_repair==1].length_of_study_time_step,np.linspace(0,100,31))
    edges[0],edges[-1]=0,510.001
    run_one(cp/'scania_timesnet_quant_v1.pt',v,old,edges,'42（复测，训练未核实）',next(logs.glob('scania_timesnet_quant_v1*log')),True)
if __name__=='__main__':main()
