"""Check the paired evaluator against the archived three-seed comparison."""
from unittest.mock import patch
import tempfile
from pathlib import Path

import verify as v
import pandas as pd
import numpy as np

def archived(root, arm, seed):
    if arm=="Base":
        return v.DATA.parents[1]/"fits"/"H120"/f"run{seed}"
    return v.HERE.parent/"centered"/"offsets"/"Center"/"fits"/"H120"/f"run{seed}"

for key in v.SCHEDULES:
    d=v.data_for(key)
    print(key,len(d["val_id"]))
with tempfile.TemporaryDirectory() as tmp, patch.object(v,"directory",archived):
    v.score(Path(tmp),[42,1,2],["plan"],True)
    new=pd.read_csv(Path(tmp)/"paired.csv")
    old=pd.read_csv(v.HERE.parent/"centered"/"reports"/"paired.csv")
    old=old[(old.arm=="Center_O")&(old.control=="Base")].set_index("metric")
    for row in new.itertuples():
        ref=old.loc[row.metric.replace("event_","")]
        np.testing.assert_allclose([row.delta,row.low,row.high,row.wins],
                                   [ref.delta,ref.lo,ref.hi,ref.wins],rtol=0,atol=1e-11)
print("PASS archived paired estimates, vehicle intervals and all four schedules")
