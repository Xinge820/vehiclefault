"""B12 dependencies and aligned, archived B10 / B11 predictions."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
B10=HERE.parent/'b10'
B11=HERE.parent/'b11'
sys.path[:0]=[str(B10),str(B11)]
import fit10
import score10 as s
import coord
from fit10 import SEEDS,FIRST,NEW,b
KEYS=b.KEYS


def read(arm,seed,k,d):
    if arm in ('Times9','Coord'):
        return s.curves(arm,seed,k,d)
    if arm in ('Stable','Reverse'):
        root=B11/'fixed'
    else:
        root=HERE
    with patch.object(s,'source',lambda a,i:root):
        return s.curves(arm,seed,k,d)


def conditional(d,score):
    """Split pairs by first and second vehicle length. Keep the same risk set."""
    first,m=s.a.matrices(d['u'],d['event'])
    i,j=np.where(m)
    i=first[i]
    g=np.searchsorted([12,24],d['n'])
    code=3*g[i]+g[j]
    vote=(score[i]>score[j])+.5*(score[i]==score[j])
    counts=np.bincount(code,minlength=9)
    return counts,np.bincount(code,weights=vote,minlength=9)/counts
