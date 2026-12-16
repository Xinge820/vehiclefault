from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
B13=HERE.parent
B14=B13/'e0'
OUT=HERE/'reports'
sys.path.insert(0,str(B14))
import fit14 as fit
from fit14 import TRAIN,KEYS,SEEDS,FIRST,b,block,np,pd,targets,digest,torch,json,expit
from final14 import final
from experts13 import losses,matching
