from pathlib import Path
import sys
B16=Path(__file__).resolve().parent.parent/'retention'
sys.path.insert(0,str(B16))
from base16 import (np,pd,torch,fit,s,b,block,SEEDS,TRAIN,KEYS,FIRST,targets,losses,
                    interval,predictions,source,digest,B14,B15,json,ridge)
from retain16 import load as original,transform
from probe16 import labels
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reports'
STORE=ROOT/'cache'
OUT.mkdir(exist_ok=True)
STORE.mkdir(exist_ok=True)


def checkpoint(i):
    path=B16/f'models/Anchor/run{i}/adapter.pt'
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert ck['arm']=='Anchor' and ck['seed']==i and ck['source']==digest(source(i))
    return ck
