"""Run both archived 303-step demo exports on seed-42 internal validation vehicles."""
import sys
import numpy as np,pandas as pd,torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset,DataLoader
from pathlib import Path
import os
from common import HERE,DATA,PROJECT,rows_to,compare,HEADER
DEMO=Path(os.environ["HISTORICAL_DEMO_ROOT"])
sys.path.insert(0,str(DEMO))
sys.path.insert(0,str(DEMO/"src"))
from source import attention
sys.modules["layers.SelfAttention_Family"] = attention
import my_models as demo
from sksurv.metrics import concordance_index_censored

class RawWindowDataset(Dataset):
    def __init__(self, records):
        self.records=records
    def __len__(self):
        return len(self.records)
    def __getitem__(self,i):
        v=self.records[i]
        x=v['seq'][-303:]
        padded=np.zeros((303,205),np.float32); padded[-len(x):]=x
        return torch.from_numpy(padded),float(v['tte']),int(v['repair_flag'])

@torch.inference_mode()
def main():
    w=HERE/'weights/sequence'
    demo.CKPT_DIR=str(w)
    p=demo.load_preprocessor()
    df=pd.read_csv(DATA/'train_tte.csv'); spec=pd.read_csv(DATA/'train_specifications.csv')
    _,val=train_test_split(list(set(df.vehicle_id)),random_state=42,test_size=.2)
    chunks=pd.read_csv(DATA/'train_operational_readouts.csv',chunksize=100000)
    op=pd.concat([c[c.vehicle_id.isin(val)] for c in chunks],ignore_index=True)
    records=p.build_vehicle_sequences(op,spec[spec.vehicle_id.isin(val)],df[df.vehicle_id.isin(val)],mode='train')
    del op
    ds=RawWindowDataset(records)
    maximum=torch.load(w/'preproc_state_1204_v3.pt',weights_only=False,map_location='cpu')['global_T_max']
    assert len(ds)==4710
    for family,build in [('patchtst',demo.build_patchtst_surv_model),('timesnet',demo.build_timesnet_surv_model)]:
        name='scania_'+family+'_survival_best'
        model,_=build('cuda',name+'.pt')
        state=torch.load(w/(name+'.pt'),mmap=True,map_location='cpu',weights_only=True)
        model.load_state_dict(state,strict=True)
        grid=(torch.arange(40,device='cuda')+.5)*maximum/40
        pred=[]; times=[]; events=[]
        for x,t,e in DataLoader(ds,batch_size=64):
            h=model(x.to('cuda'))['hazard_logits'].sigmoid(); surv=(1-h).cumprod(1)
            prev=torch.cat([torch.ones_like(surv[:,:1]),surv[:,:-1]],dim=1)
            pred.extend(((prev*h*grid).sum(1)+surv[:,-1]*maximum).cpu().numpy()); times.extend(t.numpy()); events.extend(e.numpy())
        risk=-np.array(pred); target=np.array(times); event=np.array(events).astype(bool)
        eligible=target[None,:]>target[event,None]
        pairs=risk[event,None]-risk[None,:]
        ci=((pairs[eligible]>0).sum()+.5*(pairs[eligible]==0).sum())/eligible.sum()
        rows_to(HERE/'parts'/(name+'.csv'),HEADER,[compare(name,'42（复测）','303步交付版，全量内部验证，均匀40箱含尾部',len(ds),'c_index',ci)])
        print(name,len(ds),ci,flush=True)
if __name__=='__main__': main()
