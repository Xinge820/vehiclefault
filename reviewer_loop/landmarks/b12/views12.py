"""Keep B10 patch boundaries, amplitude, fusion and time priors."""
from contextlib import contextmanager
from unittest.mock import patch
from context12 import coord

ORIGINAL=coord.views
MODES=('base','global','local','both')


def split(z,valid,fill,mode):
    if fill or mode not in MODES:
        raise ValueError('Expected B10 masked views and a known mode')
    dense,local=ORIGINAL(z,valid,False)
    if mode in ('global','both'):
        # Mix each real row with its patch mean. No value enters a padding slot.
        count=valid.sum(-1,keepdim=True).clamp_min(1)
        center=dense.sum(-1)/count
        dense=.5*(dense+center.unsqueeze(-1)*valid[:,:,None,:])
    if mode in ('local','both'):
        # Right alignment puts the most recent valid measurement at position four.
        local=.5*(local+z[:,:,:,-1].masked_fill(~valid[:,:,-1:],0.))
    return dense,local


@contextmanager
def mode12(mode):
    with patch.object(coord,'views',lambda z,m,f:split(z,m,f,mode)):
        yield
