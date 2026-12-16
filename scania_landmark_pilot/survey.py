from pathlib import Path
import sys
import pandas as pd
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'src'))
from src.scania_split import split_scania_vids
DATA = ROOT/'datasets/scania'
def split():
    y = pd.read_csv(DATA/'train_tte.csv')
    assert y.vehicle_id.is_unique
    s = split_scania_vids(y,42)
    assert not (s.train & s.selection_val or s.train & s.survival_test or s.selection_val & s.survival_test)
    return y.set_index('vehicle_id').rename(columns={'length_of_study_time_step':'Y','in_study_repair':'event'}),s

if __name__ == '__main__':
    y,s = split()
    print('Split counts',len(s.train),len(s.selection_val),len(s.survival_test))
    x = pd.read_csv(DATA/'train_operational_readouts.csv',usecols=['vehicle_id','time_step'])
    x = x[x.vehicle_id.isin(s.train)]
    assert not x.duplicated().any()
    rows = []
    for t in [75,100,150,200,250,300]:
        hist = x[x.time_step<=t].groupby('vehicle_id').time_step.agg(['size','max'])
        a = y.loc[sorted(s.train)].query('Y > @t').join(hist, how='inner')
        u = a.Y-t
        rows.append(dict(t=t,n=len(a),n4=(a['size']>=4).sum(),median_n=a['size'].median(),max_n=a['size'].max(),events=a.event.sum(),
                         events48=a.event[u<=48].sum(),events120=a.event[u<=120].sum(),at120=(u>120).sum(),median_lag=(t-a['max']).median()))
    frame=pd.DataFrame(rows)
    print(frame.to_string(index=False))
    frame.to_csv(HERE/'train_survey.csv',index=False)

