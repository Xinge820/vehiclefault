"""Post hoc diagnostic. Compare only pairs with the same number of visible input rows."""
import numpy as np
import pandas as pd
from pathlib import Path
here=Path(__file__).resolve().parent
data=np.load(here/'development.npz')
routes=np.load(here/'routes.npz')
assert np.array_equal(data['val_id'],routes['id'])
length=data['val_timing'][:,0]
print(pd.crosstab(routes['padded'],routes['route']).reindex(columns=[0,1,2],fill_value=0))
e,u=data['val_event'],data['val_u']
event=e&(u<=120)
pair=(u[event,None]<u[None,:])&(length[event,None]==length[None,:])
print('Equal visible length, comparable pairs',pair.sum(),'contributing events',pair.any(1).sum())
rows=[]
for name in ['TimeCox','CoxPH','RSF','LSTM','TimesNet','Proposed']:
    pred=np.load(here/(name+'.npz'))
    assert np.array_equal(data['val_id'],pred['id'])
    risk=1-pred['S'][:,-1]
    diff=(risk[event,None]-risk[None,:])[pair]
    rows.append(dict(model=name,C_equal_length=(diff>0).mean()+.5*(diff==0).mean()))
table=pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv(here/'same_length.csv',index=False)

