from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'base_rate'))
from base25 import *
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reports'
OUT.mkdir(exist_ok=True)
ARMS=['Shared','Routed']
