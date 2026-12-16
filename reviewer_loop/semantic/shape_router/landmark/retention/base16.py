from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
B15=HERE.parent/'e12'
sys.path.insert(0,str(B15))
from fit15 import (np,torch,pd,json,fit,block,b,digest,aux,ridge,TRAIN,KEYS,SEEDS,FIRST,
                   B13,B14,load_forced,targets,losses,stats)
from cache14 import Model,cache_for,adapter,source
from score14 import s,predictions,interval
OUT=HERE/'reports'
CACHE=HERE/'cache'
OUT.mkdir(exist_ok=True)
