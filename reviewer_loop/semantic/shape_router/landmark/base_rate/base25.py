from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'shared_base'))
from base24 import *
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reports'
OUT.mkdir(exist_ok=True)
RATES={'Slow':1e-6,'Frozen':0.}
ARMS=list(RATES)
