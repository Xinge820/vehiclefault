from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'joint'))
import train20 as tr
import score20 as prev
from base20 import (np,pd,torch,json,SEEDS,TRAIN,KEYS,checkpoint,digest,source,old,sc,patch,
                    b,adapter,cache_for,batches,weights,Window,Model,start,prepare)
OUT=ROOT/'reports'
OUT.mkdir(exist_ok=True)
