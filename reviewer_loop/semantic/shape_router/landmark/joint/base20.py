from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'encoding'))
from base19 import np,pd,torch,json,SEEDS,TRAIN,KEYS,checkpoint,digest,source,old,sc,patch
from fit13 import b,adapter,cache_for,batches,weights,Window
from predict13 import Model
OUT=ROOT/'reports'
OUT.mkdir(exist_ok=True)
ARMS=['Plain','Align']


def start(model,i):
    if model is None:model=Model('Parts',i)
    else:model.load(i)
    net=model.net
    ck=checkpoint(i)
    net.moe.backbone.net.load_state_dict(ck['trunk'])
    with torch.no_grad():
        net.moe.lora_b.copy_(ck['B'])
        net.moe.lora_a.copy_(ck['A'])
    return model


def prepare():
    rows,_,_,weight,sha=b.prepare()
    ctx=cache_for('parts',rows,'cuda')
    model=start(None,SEEDS[0])
    print('Ready',sha,weight,flush=True)
    return model,rows,ctx,weight,sha
