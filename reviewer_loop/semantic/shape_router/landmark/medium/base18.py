from pathlib import Path
import sys
B17=Path(__file__).resolve().parent.parent/'length'
sys.path.insert(0,str(B17))
import fit17 as f
from fit17 import (np,pd,torch,SEEDS,TRAIN,KEYS,band,fit,s,block,source,
                   digest,targets,losses,predictions,interval,checkpoint,STORE)
from score17 import masks
from unittest.mock import patch
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reports'
OUT.mkdir(exist_ok=True)
