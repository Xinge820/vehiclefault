import gc,json,sys
from types import SimpleNamespace
import pandas as pd
import torch
from common import HERE,PROJECT,DATA,compare,rows_to,HEADER
sys.path.insert(0,str(PROJECT))
from experiment import run_deephit_scania_survival_fair as ref
from pycox.models import DeepHitSingle
from torchtuples.practical import MLPVanilla

def evaluate_seed(seed):
    directory=HERE/'weights/fair'
    stem='deephit_scania_survival_fair'+('' if seed==42 else f'_seed{seed}')
    prep_state=torch.load(directory/(stem+'_preproc.pt'),weights_only=False,map_location='cpu')
    prep,edges=ref.restore_preprocessor_from_state(str(directory/(stem+'_preproc.pt')),8,32)
    ids={split:set(prep_state[key]) for split,key in [('selection_val','selection_val_vids'),('survival_test','survival_test_vids')]}
    selected=set.union(*ids.values())
    tte=pd.read_csv(DATA/'train_tte.csv')
    spec=pd.read_csv(DATA/'train_specifications.csv')
    chunks=pd.read_csv(DATA/'train_operational_readouts.csv',chunksize=100000)
    op=pd.concat([c[c.vehicle_id.isin(selected)] for c in chunks],ignore_index=True)
    v=prep.build_vehicle_sequences(op,spec[spec.vehicle_id.isin(selected)],tte[tte.vehicle_id.isin(selected)],mode='train')
    del op
    data={split:ref.vehicle_features([x for x in v if x['vid'] in idx],prep,edges,'window_flat') for split,idx in ids.items()}
    del v
    result=[]
    name=stem
    state=torch.load(directory/(name+'.pt'),map_location='cpu',weights_only=False)
    config=SimpleNamespace(**state['args'])
    assert config.seed==seed
    net=MLPVanilla(data['selection_val']['x'].shape[1],[config.hidden]*config.layers,len(state['duration_index']),batch_norm=True,dropout=config.dropout)
    net.load_state_dict(state['state_dict'],strict=True)
    model=DeepHitSingle(net,duration_index=state['duration_index'],device='cpu')
    history=json.loads((HERE/'reference'/(name+'.json')).read_text())
    for split,feature in data.items():
        s=ref.predict_survival(model,state['scaler'],feature)
        scores=ref.survival_to_lifetime_metrics(s,feature,edges)
        for metric,reference in history[split].items():
            n=len(s) if metric in ('c_index','ibs','td_auc') else int(feature['event'].sum())
            result.append(compare('DeepHit (fair)',seed,split,n,metric,scores[metric],reference,4 if metric in ('c_index','td_auc','ibs') else 2))
        print(seed,split,len(s),scores['c_index'],flush=True)
    return result

def main():
    rows=[]
    for seed in (42,1,2):
        rows.extend(evaluate_seed(seed))
        gc.collect()
    rows_to(HERE/'parts/fair.csv',HEADER,rows)
if __name__=='__main__': main()
