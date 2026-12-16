from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'medium'))
import score18 as sc
from fit18 import (np,pd,torch,f,SEEDS,TRAIN,KEYS,patch,expit,fit,source,digest,checkpoint,
                   block,STORE,band,solve,load as old)
import retain16 as rt
import cache17
import json
from fit15 import aux
OUT=ROOT/'reports'
CACHE=ROOT/'cache'
for folder in (OUT,CACHE):folder.mkdir(exist_ok=True)


def ref(i):
    ck=checkpoint(i)
    b=torch.load(source(i),map_location='cpu',weights_only=True)
    W=b['state']['head_hazard.weight'].double().numpy().T
    bias=b['offset'].double().numpy()+b['state']['head_hazard.bias'].double().numpy()
    A,B=[ck[k].double().numpy() for k in ('A','B')]
    D=8*B@A@W
    return ck,b,W,bias,D


def training(i):
    d=f.training(i)
    ck,b,W,bias,D=ref(i)
    z=d['x'].astype(float)@(W+D[1])+bias
    return d,z
